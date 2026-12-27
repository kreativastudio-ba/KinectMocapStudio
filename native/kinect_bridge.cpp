#include <Windows.h>
#include <Kinect.h>
#include <objbase.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#ifdef KINECT_BRIDGE_EXPORTS
#define KB_API __declspec(dllexport)
#else
#define KB_API __declspec(dllimport)
#endif

namespace {

constexpr int COLOR_W = 1920;
constexpr int COLOR_H = 1080;
constexpr int COLOR_COUNT = COLOR_W * COLOR_H;

constexpr int DEPTH_W = 512;
constexpr int DEPTH_H = 424;
constexpr int DEPTH_COUNT = DEPTH_W * DEPTH_H;

template <typename T>
inline void SafeRelease(T*& ptr) {
    if (ptr != nullptr) {
        ptr->Release();
        ptr = nullptr;
    }
}

struct KinectBodyData {
    uint64_t tracking_id;
    int32_t body_slot;
    int32_t is_tracked;
    int32_t hand_left_state;
    int32_t hand_left_conf;
    int32_t hand_right_state;
    int32_t hand_right_conf;
    uint32_t clipped_edges;
    int32_t _pad0;
    float joints_3d[JointType_Count][3];
    float joints_color_2d[JointType_Count][2];
    float joints_depth_2d[JointType_Count][2];
    float joints_quat[JointType_Count][4];
    int32_t joints_state[JointType_Count];
};

struct KinectFrameOut {
    int64_t timestamp_us;
    uint8_t* color_bgra;
    uint16_t* depth;
    uint8_t* body_index;
    float* depth_to_color;
    float floor_plane[4];
    int32_t body_count;
    int32_t has_floor;
    KinectBodyData bodies[BODY_COUNT];
};

struct KinectContext {
    IKinectSensor* sensor = nullptr;
    IMultiSourceFrameReader* reader = nullptr;
    ICoordinateMapper* mapper = nullptr;

    std::mutex mtx;
    std::vector<uint8_t> last_color_bgra;
    std::vector<uint16_t> last_depth;
    std::vector<uint8_t> last_body_index;
    std::vector<PointF> depth_table;
    std::vector<ColorSpacePoint> d2c_cache;
    std::vector<DepthSpacePoint> c2d_cache;

    bool has_depth_table = false;
    bool has_valid_frame = false;
    bool d2c_valid = false;
    bool c2d_valid = false;
    int64_t last_timestamp_us = 0;

    KinectContext() {
        last_color_bgra.resize(static_cast<size_t>(COLOR_COUNT) * 4, 0);
        last_depth.resize(DEPTH_COUNT, 0);
        last_body_index.resize(DEPTH_COUNT, 255);
        depth_table.resize(DEPTH_COUNT);
        d2c_cache.resize(DEPTH_COUNT);
        c2d_cache.resize(COLOR_COUNT);
    }

    ~KinectContext() {
        SafeRelease(reader);
        SafeRelease(mapper);
        if (sensor != nullptr) {
            sensor->Close();
            SafeRelease(sensor);
        }
    }

    void TryFetchDepthTable() {
        if (has_depth_table || mapper == nullptr) return;
        const int center = (DEPTH_H / 2) * DEPTH_W + (DEPTH_W / 2);

        // Method 1: SDK factory lookup table
        UINT32 count = 0;
        PointF* table = nullptr;
        HRESULT hr = mapper->GetDepthFrameToCameraSpaceTable(&count, &table);
        if (SUCCEEDED(hr) && table != nullptr && count == DEPTH_COUNT) {
            if (std::isfinite(table[center].X) && std::isfinite(table[center].Y) &&
                std::fabs(table[center].X) < 5.0f && std::fabs(table[center].Y) < 5.0f) {
                std::memcpy(depth_table.data(), table, sizeof(PointF) * DEPTH_COUNT);
                has_depth_table = true;
            }
            CoTaskMemFree(table);
            if (has_depth_table) return;
        } else if (table != nullptr) {
            CoTaskMemFree(table);
        }

        // Method 2: Derive exact unit ray table via MapDepthFrameToCameraSpace at Z = 1.000 m
        std::vector<uint16_t> unit_depth(DEPTH_COUNT, 1000);
        std::vector<CameraSpacePoint> cam_pts(DEPTH_COUNT);
        hr = mapper->MapDepthFrameToCameraSpace(DEPTH_COUNT, unit_depth.data(), DEPTH_COUNT, cam_pts.data());
        if (SUCCEEDED(hr) &&
            std::isfinite(cam_pts[center].X) && std::isfinite(cam_pts[center].Y) &&
            std::fabs(cam_pts[center].Z - 1.0f) < 0.05f) {
            for (int i = 0; i < DEPTH_COUNT; ++i) {
                if (std::isfinite(cam_pts[i].X) && std::isfinite(cam_pts[i].Y) && cam_pts[i].Z > 0.1f) {
                    depth_table[i].X = cam_pts[i].X / cam_pts[i].Z;
                    depth_table[i].Y = cam_pts[i].Y / cam_pts[i].Z;
                } else {
                    depth_table[i].X = std::numeric_limits<float>::quiet_NaN();
                    depth_table[i].Y = std::numeric_limits<float>::quiet_NaN();
                }
            }
            has_depth_table = true;
        }
    }

    bool EnsureD2C() {
        if (d2c_valid) return true;
        if (!has_valid_frame || mapper == nullptr) return false;
        HRESULT hr = mapper->MapDepthFrameToColorSpace(
            DEPTH_COUNT, last_depth.data(), DEPTH_COUNT, d2c_cache.data());
        if (SUCCEEDED(hr)) {
            d2c_valid = true;
            return true;
        }
        return false;
    }

    bool EnsureC2D() {
        if (c2d_valid) return true;
        if (!has_valid_frame || mapper == nullptr) return false;
        HRESULT hr = mapper->MapColorFrameToDepthSpace(
            DEPTH_COUNT, last_depth.data(), COLOR_COUNT, c2d_cache.data());
        if (SUCCEEDED(hr)) {
            c2d_valid = true;
            return true;
        }
        return false;
    }
};

}  // namespace

extern "C" {

KB_API void* kinect_create() {
    auto* ctx = new KinectContext();
    HRESULT hr = GetDefaultKinectSensor(&ctx->sensor);
    if (FAILED(hr) || ctx->sensor == nullptr) {
        delete ctx;
        return nullptr;
    }

    hr = ctx->sensor->Open();
    if (FAILED(hr)) {
        delete ctx;
        return nullptr;
    }

    hr = ctx->sensor->get_CoordinateMapper(&ctx->mapper);
    if (FAILED(hr) || ctx->mapper == nullptr) {
        delete ctx;
        return nullptr;
    }

    DWORD types = FrameSourceTypes_Color |
                  FrameSourceTypes_Depth |
                  FrameSourceTypes_Body |
                  FrameSourceTypes_BodyIndex;
    hr = ctx->sensor->OpenMultiSourceFrameReader(types, &ctx->reader);
    if (FAILED(hr) || ctx->reader == nullptr) {
        delete ctx;
        return nullptr;
    }

    ctx->TryFetchDepthTable();
    return static_cast<void*>(ctx);
}

KB_API void kinect_destroy(void* handle) {
    if (handle == nullptr) return;
    auto* ctx = static_cast<KinectContext*>(handle);
    delete ctx;
}

KB_API int32_t kinect_is_available(void* handle) {
    if (handle == nullptr) return 0;
    auto* ctx = static_cast<KinectContext*>(handle);
    if (ctx->sensor == nullptr) return 0;
    BOOLEAN avail = FALSE;
    HRESULT hr = ctx->sensor->get_IsAvailable(&avail);
    return (SUCCEEDED(hr) && avail) ? 1 : 0;
}

KB_API int32_t kinect_get_depth_table(void* handle, float* out_xy) {
    if (handle == nullptr || out_xy == nullptr) return 0;
    auto* ctx = static_cast<KinectContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    ctx->TryFetchDepthTable();
    if (!ctx->has_depth_table) return 0;
    for (int i = 0; i < DEPTH_COUNT; ++i) {
        out_xy[i * 2 + 0] = ctx->depth_table[i].X;
        out_xy[i * 2 + 1] = ctx->depth_table[i].Y;
    }
    return 1;
}

KB_API int32_t kinect_poll_frame(void* handle, KinectFrameOut* out) {
    if (handle == nullptr || out == nullptr) return -1;
    auto* ctx = static_cast<KinectContext*>(handle);
    if (ctx->reader == nullptr) return -1;

    IMultiSourceFrame* multi = nullptr;
    HRESULT hr = ctx->reader->AcquireLatestFrame(&multi);
    if (FAILED(hr) || multi == nullptr) {
        return 0;  // Pending
    }

    IColorFrameReference* color_ref = nullptr;
    IDepthFrameReference* depth_ref = nullptr;
    IBodyFrameReference* body_ref = nullptr;
    IBodyIndexFrameReference* bidx_ref = nullptr;

    IColorFrame* color_frame = nullptr;
    IDepthFrame* depth_frame = nullptr;
    IBodyFrame* body_frame = nullptr;
    IBodyIndexFrame* bidx_frame = nullptr;

    bool ok_color = false;
    bool ok_depth = false;
    bool ok_body = false;
    bool ok_bidx = false;

    if (SUCCEEDED(multi->get_ColorFrameReference(&color_ref)) && color_ref) {
        ok_color = SUCCEEDED(color_ref->AcquireFrame(&color_frame)) && color_frame != nullptr;
    }
    if (SUCCEEDED(multi->get_DepthFrameReference(&depth_ref)) && depth_ref) {
        ok_depth = SUCCEEDED(depth_ref->AcquireFrame(&depth_frame)) && depth_frame != nullptr;
    }
    if (SUCCEEDED(multi->get_BodyFrameReference(&body_ref)) && body_ref) {
        ok_body = SUCCEEDED(body_ref->AcquireFrame(&body_frame)) && body_frame != nullptr;
    }
    if (SUCCEEDED(multi->get_BodyIndexFrameReference(&bidx_ref)) && bidx_ref) {
        ok_bidx = SUCCEEDED(bidx_ref->AcquireFrame(&bidx_frame)) && bidx_frame != nullptr;
    }

    int32_t result = 0;
    if (ok_color && ok_depth) {
        std::lock_guard<std::mutex> lock(ctx->mtx);

        TIMESPAN rel_time = 0;
        depth_frame->get_RelativeTime(&rel_time);
        int64_t ts_us = static_cast<int64_t>(rel_time / 10);  // 100ns ticks -> us
        ctx->last_timestamp_us = ts_us;
        out->timestamp_us = ts_us;

        // Copy Color BGRA
        ColorImageFormat img_fmt = ColorImageFormat_None;
        color_frame->get_RawColorImageFormat(&img_fmt);
        HRESULT hr_c = E_FAIL;
        if (img_fmt == ColorImageFormat_Bgra) {
            hr_c = color_frame->CopyRawFrameDataToArray(
                static_cast<UINT>(ctx->last_color_bgra.size()),
                ctx->last_color_bgra.data());
        } else {
            hr_c = color_frame->CopyConvertedFrameDataToArray(
                static_cast<UINT>(ctx->last_color_bgra.size()),
                ctx->last_color_bgra.data(),
                ColorImageFormat_Bgra);
        }

        // Copy Depth
        HRESULT hr_d = depth_frame->CopyFrameDataToArray(
            DEPTH_COUNT, ctx->last_depth.data());

        // Copy BodyIndex
        if (ok_bidx) {
            bidx_frame->CopyFrameDataToArray(DEPTH_COUNT, ctx->last_body_index.data());
        } else {
            std::fill(ctx->last_body_index.begin(), ctx->last_body_index.end(), static_cast<uint8_t>(255));
        }

        if (SUCCEEDED(hr_c) && SUCCEEDED(hr_d)) {
            ctx->has_valid_frame = true;
            ctx->d2c_valid = false;
            ctx->c2d_valid = false;
            ctx->TryFetchDepthTable();

            if (out->color_bgra != nullptr) {
                std::memcpy(out->color_bgra, ctx->last_color_bgra.data(), ctx->last_color_bgra.size());
            }
            if (out->depth != nullptr) {
                std::memcpy(out->depth, ctx->last_depth.data(), sizeof(uint16_t) * DEPTH_COUNT);
            }
            if (out->body_index != nullptr) {
                std::memcpy(out->body_index, ctx->last_body_index.data(), DEPTH_COUNT);
            }
            if (out->depth_to_color != nullptr && ctx->EnsureD2C()) {
                for (int i = 0; i < DEPTH_COUNT; ++i) {
                    out->depth_to_color[i * 2 + 0] = ctx->d2c_cache[i].X;
                    out->depth_to_color[i * 2 + 1] = ctx->d2c_cache[i].Y;
                }
            }

            // Copy Body Frame
            out->body_count = 0;
            out->has_floor = 0;
            std::memset(out->floor_plane, 0, sizeof(out->floor_plane));
            std::memset(out->bodies, 0, sizeof(out->bodies));

            if (ok_body) {
                Vector4 fp{};
                if (SUCCEEDED(body_frame->get_FloorClipPlane(&fp))) {
                    float norm2 = fp.x * fp.x + fp.y * fp.y + fp.z * fp.z;
                    if (norm2 > 0.01f) {
                        out->floor_plane[0] = fp.x;
                        out->floor_plane[1] = fp.y;
                        out->floor_plane[2] = fp.z;
                        out->floor_plane[3] = fp.w;
                        out->has_floor = 1;
                    }
                }

                IBody* ppBodies[BODY_COUNT] = {nullptr};
                if (SUCCEEDED(body_frame->GetAndRefreshBodyData(BODY_COUNT, ppBodies))) {
                    for (int b = 0; b < BODY_COUNT; ++b) {
                        IBody* pBody = ppBodies[b];
                        if (pBody == nullptr) continue;

                        BOOLEAN tracked = FALSE;
                        if (SUCCEEDED(pBody->get_IsTracked(&tracked)) && tracked) {
                            KinectBodyData& dst = out->bodies[out->body_count];
                            dst.body_slot = b;
                            dst.is_tracked = 1;

                            UINT64 tid = 0;
                            pBody->get_TrackingId(&tid);
                            dst.tracking_id = tid;

                            HandState hl = HandState_Unknown, hr_s = HandState_Unknown;
                            TrackingConfidence cl = TrackingConfidence_Low, cr = TrackingConfidence_Low;
                            pBody->get_HandLeftState(&hl);
                            pBody->get_HandLeftConfidence(&cl);
                            pBody->get_HandRightState(&hr_s);
                            pBody->get_HandRightConfidence(&cr);
                            dst.hand_left_state = static_cast<int32_t>(hl);
                            dst.hand_left_conf = static_cast<int32_t>(cl);
                            dst.hand_right_state = static_cast<int32_t>(hr_s);
                            dst.hand_right_conf = static_cast<int32_t>(cr);

                            DWORD clipped = 0;
                            pBody->get_ClippedEdges(&clipped);
                            dst.clipped_edges = static_cast<uint32_t>(clipped);

                            Joint joints[JointType_Count];
                            JointOrientation orients[JointType_Count];
                            bool got_j = SUCCEEDED(pBody->GetJoints(JointType_Count, joints));
                            bool got_o = SUCCEEDED(pBody->GetJointOrientations(JointType_Count, orients));

                            if (got_j) {
                                for (int j = 0; j < JointType_Count; ++j) {
                                    const auto& p = joints[j].Position;
                                    dst.joints_3d[j][0] = p.X;
                                    dst.joints_3d[j][1] = p.Y;
                                    dst.joints_3d[j][2] = p.Z;
                                    dst.joints_state[j] = static_cast<int32_t>(joints[j].TrackingState);

                                    ColorSpacePoint csp{};
                                    if (SUCCEEDED(ctx->mapper->MapCameraPointToColorSpace(p, &csp)) &&
                                        std::isfinite(csp.X) && std::isfinite(csp.Y)) {
                                        dst.joints_color_2d[j][0] = csp.X;
                                        dst.joints_color_2d[j][1] = csp.Y;
                                    } else {
                                        dst.joints_color_2d[j][0] = -1.0f;
                                        dst.joints_color_2d[j][1] = -1.0f;
                                    }

                                    DepthSpacePoint dsp{};
                                    if (SUCCEEDED(ctx->mapper->MapCameraPointToDepthSpace(p, &dsp)) &&
                                        std::isfinite(dsp.X) && std::isfinite(dsp.Y)) {
                                        dst.joints_depth_2d[j][0] = dsp.X;
                                        dst.joints_depth_2d[j][1] = dsp.Y;
                                    } else {
                                        dst.joints_depth_2d[j][0] = -1.0f;
                                        dst.joints_depth_2d[j][1] = -1.0f;
                                    }

                                    if (got_o) {
                                        dst.joints_quat[j][0] = orients[j].Orientation.x;
                                        dst.joints_quat[j][1] = orients[j].Orientation.y;
                                        dst.joints_quat[j][2] = orients[j].Orientation.z;
                                        dst.joints_quat[j][3] = orients[j].Orientation.w;
                                    } else {
                                        dst.joints_quat[j][3] = 1.0f;
                                    }
                                }
                            }
                            out->body_count++;
                        }
                        SafeRelease(ppBodies[b]);
                    }
                }
            }
            result = 1;
        }
    }

    SafeRelease(color_frame);
    SafeRelease(depth_frame);
    SafeRelease(body_frame);
    SafeRelease(bidx_frame);
    SafeRelease(color_ref);
    SafeRelease(depth_ref);
    SafeRelease(body_ref);
    SafeRelease(bidx_ref);
    SafeRelease(multi);

    return result;
}

KB_API int32_t kinect_compute_point_cloud(
    void* handle,
    int32_t stride,
    int32_t foreground_only,
    int32_t target_body_slot,
    float* out_xyz,
    uint8_t* out_rgb,
    int32_t max_points) {
    if (handle == nullptr || out_xyz == nullptr || out_rgb == nullptr || max_points <= 0) {
        return 0;
    }
    auto* ctx = static_cast<KinectContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    ctx->TryFetchDepthTable();
    if (!ctx->has_valid_frame || !ctx->has_depth_table) return 0;
    if (!ctx->EnsureD2C()) return 0;

    if (stride < 1) stride = 1;
    int32_t count = 0;

    for (int y = 0; y < DEPTH_H && count < max_points; y += stride) {
        const int row_off = y * DEPTH_W;
        for (int x = 0; x < DEPTH_W && count < max_points; x += stride) {
            const int idx = row_off + x;
            const uint16_t d_mm = ctx->last_depth[idx];
            if (d_mm < 400 || d_mm > 5000) continue;

            const uint8_t bi = ctx->last_body_index[idx];
            if (foreground_only) {
                if (target_body_slot >= 0) {
                    if (bi != static_cast<uint8_t>(target_body_slot)) continue;
                } else {
                    if (bi == 255) continue;
                }
            }

            const PointF& ray = ctx->depth_table[idx];
            if (!std::isfinite(ray.X) || !std::isfinite(ray.Y)) continue;

            const float d_m = static_cast<float>(d_mm) * 0.001f;
            out_xyz[count * 3 + 0] = ray.X * d_m;
            out_xyz[count * 3 + 1] = ray.Y * d_m;
            out_xyz[count * 3 + 2] = d_m;

            const ColorSpacePoint& csp = ctx->d2c_cache[idx];
            int cx = static_cast<int>(std::lround(csp.X));
            int cy = static_cast<int>(std::lround(csp.Y));
            if (cx >= 0 && cx < COLOR_W && cy >= 0 && cy < COLOR_H) {
                const size_t coff = static_cast<size_t>(cy * COLOR_W + cx) * 4;
                out_rgb[count * 3 + 0] = ctx->last_color_bgra[coff + 2];  // R
                out_rgb[count * 3 + 1] = ctx->last_color_bgra[coff + 1];  // G
                out_rgb[count * 3 + 2] = ctx->last_color_bgra[coff + 0];  // B
            } else {
                out_rgb[count * 3 + 0] = 140;
                out_rgb[count * 3 + 1] = 150;
                out_rgb[count * 3 + 2] = 165;
            }
            count++;
        }
    }
    return count;
}

KB_API int32_t kinect_sample_3d_from_color_uv(
    void* handle,
    const float* uv_in,
    int32_t num_points,
    int32_t target_body_slot,
    int32_t patch_radius,
    float* out_xyz,
    uint8_t* out_valid) {
    if (handle == nullptr || uv_in == nullptr || out_xyz == nullptr || out_valid == nullptr || num_points <= 0) {
        return 0;
    }
    auto* ctx = static_cast<KinectContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    ctx->TryFetchDepthTable();
    if (!ctx->has_valid_frame || !ctx->has_depth_table) return 0;
    if (!ctx->EnsureC2D()) return 0;

    if (patch_radius < 0) patch_radius = 0;
    if (patch_radius > 24) patch_radius = 24;

    struct Sample3D {
        float x, y, z;
    };
    std::vector<Sample3D> fg_samples;
    std::vector<Sample3D> bg_samples;
    fg_samples.reserve(64);
    bg_samples.reserve(64);

    int32_t valid_count = 0;
    const int step = (patch_radius >= 6) ? 2 : 1;

    for (int p = 0; p < num_points; ++p) {
        const float uf = uv_in[p * 2 + 0];
        const float vf = uv_in[p * 2 + 1];
        out_valid[p] = 0;
        out_xyz[p * 3 + 0] = 0.0f;
        out_xyz[p * 3 + 1] = 0.0f;
        out_xyz[p * 3 + 2] = 0.0f;

        if (!std::isfinite(uf) || !std::isfinite(vf)) continue;
        const int u0 = static_cast<int>(std::lround(uf));
        const int v0 = static_cast<int>(std::lround(vf));
        if (u0 < 0 || u0 >= COLOR_W || v0 < 0 || v0 >= COLOR_H) continue;

        fg_samples.clear();
        bg_samples.clear();

        for (int dv = -patch_radius; dv <= patch_radius; dv += step) {
            int cv = v0 + dv;
            if (cv < 0 || cv >= COLOR_H) continue;
            int crow = cv * COLOR_W;
            for (int du = -patch_radius; du <= patch_radius; du += step) {
                int cu = u0 + du;
                if (cu < 0 || cu >= COLOR_W) continue;
                const DepthSpacePoint& dsp = ctx->c2d_cache[crow + cu];
                if (!std::isfinite(dsp.X) || !std::isfinite(dsp.Y)) continue;
                int dx = static_cast<int>(std::lround(dsp.X));
                int dy = static_cast<int>(std::lround(dsp.Y));
                if (dx < 0 || dx >= DEPTH_W || dy < 0 || dy >= DEPTH_H) continue;

                int didx = dy * DEPTH_W + dx;
                uint16_t d_mm = ctx->last_depth[didx];
                if (d_mm < 350 || d_mm > 5500) continue;

                const PointF& ray = ctx->depth_table[didx];
                if (!std::isfinite(ray.X) || !std::isfinite(ray.Y)) continue;

                float dm = static_cast<float>(d_mm) * 0.001f;
                Sample3D s{ray.X * dm, ray.Y * dm, dm};

                uint8_t bi = ctx->last_body_index[didx];
                bool is_fg = (target_body_slot >= 0)
                                 ? (bi == static_cast<uint8_t>(target_body_slot))
                                 : (bi != 255);
                if (is_fg) {
                    fg_samples.push_back(s);
                } else {
                    bg_samples.push_back(s);
                }
            }
        }

        auto& chosen = !fg_samples.empty() ? fg_samples : bg_samples;
        if (chosen.empty()) continue;

        // Sort by depth Z and take robust median cluster
        std::sort(chosen.begin(), chosen.end(),
                  [](const Sample3D& a, const Sample3D& b) { return a.z < b.z; });
        const float med_z = chosen[chosen.size() / 2].z;

        double sx = 0.0, sy = 0.0, sz = 0.0;
        int cnt = 0;
        for (const auto& s : chosen) {
            if (std::fabs(s.z - med_z) <= 0.12f) {
                sx += s.x;
                sy += s.y;
                sz += s.z;
                cnt++;
            }
        }
        if (cnt > 0) {
            out_xyz[p * 3 + 0] = static_cast<float>(sx / cnt);
            out_xyz[p * 3 + 1] = static_cast<float>(sy / cnt);
            out_xyz[p * 3 + 2] = static_cast<float>(sz / cnt);
            out_valid[p] = fg_samples.empty() ? 1 : 2;  // 2 = foreground-confirmed, 1 = fallback
            valid_count++;
        }
    }
    return valid_count;
}

}  // extern "C"
