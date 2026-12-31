"""Mountable Dear PyGui conversation transcript pane."""

from __future__ import annotations

import re
from typing import Any

import dearpygui.dearpygui as dpg


class ConversationPane:
    """Mountable scrollable conversation transcript widget."""

    def __init__(self, tag_prefix: str = "transcript", font: str = "app_font") -> None:
        """Initialize transcript buffer and Dear PyGui widget tags.

        Parameters
        ----------
        tag_prefix : str, optional
            Prefix for Dear PyGui item tags owned by this pane.
        font : str, optional
            Font tag used to measure line wrapping.
        """
        self._panel_tag = f"{tag_prefix}_panel"
        self._text_tag = f"{tag_prefix}_text"
        self._handler_tag = f"{tag_prefix}_resize_handler"
        self._font = font
        self._raw_text = ""
        self._wrap_width = 0
        self._dirty = True
        self._scroll_pending = False

    @property
    def raw_text(self) -> str:
        """Return the unwrapped raw transcript text."""
        return self._raw_text

    def build(
        self,
        parent: int | str | None = None,
        width: int = -1,
        height: int = -1,
    ) -> str:
        """Create the scrollable conversation widgets inside a container.

        Parameters
        ----------
        parent : int | str | None, optional
            Parent Dear PyGui container; uses the active container stack if ``None``.
        width : int, optional
            Panel width passed to Dear PyGui.
        height : int, optional
            Panel height passed to Dear PyGui.

        Returns
        -------
        str
            Tag of the created scrollable panel.
        """
        panel_kwargs: dict[str, Any] = {
            "tag": self._panel_tag,
            "width": width,
            "height": height,
            "border": True,
        }
        if parent is not None:
            panel_kwargs["parent"] = parent

        with dpg.child_window(**panel_kwargs):
            dpg.add_input_text(
                label="",
                tag=self._text_tag,
                multiline=True,
                readonly=True,
                width=-1,
                height=200,
            )
        with dpg.theme() as transcript_theme:
            with dpg.theme_component(dpg.mvInputText):
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (0, 0, 0, 0))
                dpg.add_theme_color(dpg.mvThemeCol_Border, (0, 0, 0, 0))
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
        dpg.bind_item_theme(self._text_tag, transcript_theme)
        with dpg.item_handler_registry(tag=self._handler_tag):
            dpg.add_item_resize_handler(callback=self._on_resize)
        dpg.bind_item_handler_registry(self._panel_tag, self._handler_tag)
        return self._panel_tag

    def append(self, text: str) -> None:
        """Append text to the raw transcript buffer.

        Parameters
        ----------
        text : str
            Text to append.
        """
        self._raw_text += text
        self._dirty = True
        self._scroll_pending = True

    def scroll_to_bottom(self) -> None:
        """Scroll to the bottom after layout updates for the current frame."""
        if self._scroll_pending:
            maximum = dpg.get_y_scroll_max(self._panel_tag)
            dpg.set_y_scroll(self._panel_tag, maximum, when=dpg.mvSetScrollFlags_Both)
            self._scroll_pending = False

    def update(self) -> None:
        """Reflow the selectable transcript to its current pixel width."""
        width = dpg.get_item_rect_size(self._text_tag)[0]
        if width <= 0 or not self._raw_text:
            return
        wrap_width = max(120, int(width) - 12)
        if wrap_width == self._wrap_width and not self._dirty:
            return

        wrapped = self._wrap_text(self._raw_text, wrap_width)
        dpg.set_value(self._text_tag, wrapped)
        line_height = dpg.get_text_size("Ag", font=self._font)[1]
        line_count = wrapped.count("\n") + 1
        panel_height = int(dpg.get_item_rect_size(self._panel_tag)[1])
        # Keep the input taller than its text so the parent owns vertical scrolling.
        dpg.configure_item(
            self._text_tag,
            height=max(120, panel_height, int(line_height * line_count + 40)),
        )
        self._wrap_width = wrap_width
        self._dirty = False

    def _wrap_text(self, text: str, max_width: int) -> str:
        """Insert display line breaks using the active font's pixel metrics.

        Parameters
        ----------
        text : str
            Original transcript text.
        max_width : int
            Maximum line width in pixels.

        Returns
        -------
        str
            Transcript wrapped at word boundaries.
        """
        wrapped_lines: list[str] = []
        for paragraph in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if not paragraph:
                wrapped_lines.append("")
                continue

            indent = paragraph[: len(paragraph) - len(paragraph.lstrip(" \t"))]
            current_line = ""
            for token in re.findall(r"\s+|\S+", paragraph):
                candidate = current_line + token
                line_width = dpg.get_text_size(candidate, font=self._font)[0]
                if current_line.strip() and not token.isspace() and line_width > max_width:
                    wrapped_lines.append(current_line.rstrip())
                    current_line = indent + token.lstrip()
                else:
                    current_line = candidate
            wrapped_lines.append(current_line)

        return "\n".join(wrapped_lines)

    def _on_resize(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Mark the transcript for reflow after its panel resizes.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Resize event data.
        user_data : Any
            Optional callback data.
        """
        self._dirty = True
