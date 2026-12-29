"""Custom Qt Proxy Style (Fusion Base) for Optical Icon-Text Spacing & Vertical Centering.

Eliminates legacy Windows Vista Qt button-height/baseline drift and enforces a crisp,
uniform 7px gap between Lucide icons and text labels with exact vertical optical centering.
"""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import QProxyStyle, QStyle, QStyleFactory, QStyleOptionButton


class StudioProxyStyle(QProxyStyle):
    """Deterministic Fusion-based proxy style with crisp icon-text alignment."""

    ICON_TEXT_GAP = 7

    def __init__(self) -> None:
        base = QStyleFactory.create("Fusion")
        super().__init__(base)

    def drawControl(self, element, option, painter: QPainter, widget=None) -> None:
        if element == QStyle.CE_PushButtonLabel and isinstance(option, QStyleOptionButton):
            has_icon = not option.icon.isNull()
            text = option.text or ""
            # Strip Qt mnemonic ampersands for measurement/drawing while honoring escaped '&&'
            display_text = text.replace("&&", "\x00").replace("&", "").replace("\x00", "&")
            has_text = bool(display_text.strip())

            if has_icon and has_text:
                self._draw_icon_text_button(option, painter, widget, display_text)
                return
            if has_icon and not has_text:
                self._draw_icon_only_button(option, painter, widget)
                return

        super().drawControl(element, option, painter, widget)

    def _draw_icon_only_button(self, opt: QStyleOptionButton, painter: QPainter, widget) -> None:
        iw = opt.iconSize.width() if opt.iconSize.isValid() else 16
        ih = opt.iconSize.height() if opt.iconSize.isValid() else 16
        mode = self._icon_mode(opt)
        state = QIconStateOn if (opt.state & QStyle.State_On) else QIconStateOff
        pm = opt.icon.pixmap(iw, ih, mode, state)
        r = opt.rect
        x = r.x() + (r.width() - iw) // 2
        y = r.y() + (r.height() - ih) // 2
        painter.drawPixmap(x, y, pm)

    def _draw_icon_text_button(
        self, opt: QStyleOptionButton, painter: QPainter, widget, display_text: str
    ) -> None:
        painter.save()
        iw = opt.iconSize.width() if opt.iconSize.isValid() else 15
        ih = opt.iconSize.height() if opt.iconSize.isValid() else 15
        fm = opt.fontMetrics
        tw = fm.horizontalAdvance(display_text)
        total_w = iw + self.ICON_TEXT_GAP + tw

        r = opt.rect
        align_left = bool(widget is not None and widget.property("alignLeft"))
        if align_left:
            start_x = r.x() + 2
        else:
            start_x = r.x() + max(0, (r.width() - total_w) // 2)

        # Draw icon vertically dead-center
        mode = self._icon_mode(opt)
        state = QIconStateOn if (opt.state & QStyle.State_On) else QIconStateOff
        pm = opt.icon.pixmap(iw, ih, mode, state)
        iy = r.y() + (r.height() - ih) // 2
        painter.drawPixmap(start_x, iy, pm)

        # Draw text vertically centered with exact 7px gap after icon
        text_rect = QRect(start_x + iw + self.ICON_TEXT_GAP, r.y(), max(0, r.right() - (start_x + iw + self.ICON_TEXT_GAP) + 1), r.height())
        if not (opt.state & QStyle.State_Enabled):
            col = opt.palette.color(QPalette.Disabled, QPalette.ButtonText)
        else:
            col = opt.palette.color(QPalette.Active, QPalette.ButtonText)
        painter.setPen(col)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, display_text)
        painter.restore()

    @staticmethod
    def _icon_mode(opt: QStyleOptionButton):
        from PySide6.QtGui import QIcon

        if not (opt.state & QStyle.State_Enabled):
            return QIcon.Disabled
        if opt.state & QStyle.State_MouseOver:
            return QIcon.Active
        return QIcon.Normal


from PySide6.QtGui import QIcon

QIconStateOn = QIcon.On
QIconStateOff = QIcon.Off
