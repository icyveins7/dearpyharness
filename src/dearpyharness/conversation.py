"""Mountable Dear PyGui conversation pane with per-turn message boxes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import dearpygui.dearpygui as dpg

_ROLE_LABELS = {
    "user": "You",
    "agent": "Model",
    "thinking": "Model (Thinking)",
    "system": "System",
}
_ROLE_COLORS = {
    "user": ((36, 52, 74, 255), (140, 195, 255, 255)),
    "agent": ((34, 38, 46, 255), (170, 225, 175, 255)),
    "thinking": ((34, 38, 46, 255), (170, 225, 175, 255)),
    "system": ((44, 40, 34, 255), (220, 195, 135, 255)),
}


@dataclass
class _MessageEntry:
    """State and widget tags for a single message box."""

    role: str
    box_tag: str
    text_tag: str
    header_tag: str | None = None
    spinner_tag: str | None = None
    raw_text: str = ""
    wrap_width: int = 0
    dirty: bool = True
    last_open: bool | None = None
    is_active: bool = False


class ConversationPane:
    """Mountable scrollable area containing per-turn message windows."""

    def __init__(self, tag_prefix: str = "transcript", font: str = "app_font") -> None:
        """Initialize message state and Dear PyGui widget tags.

        Parameters
        ----------
        tag_prefix : str, optional
            Prefix for Dear PyGui item tags owned by this pane.
        font : str, optional
            Font tag used to measure line wrapping.
        """
        self._tag_prefix = tag_prefix
        self._panel_tag = f"{tag_prefix}_panel"
        self._handler_tag = f"{tag_prefix}_resize_handler"
        self._font = font
        self._built = False
        self._messages: list[_MessageEntry] = []
        self._scroll_pending = False
        self._last_panel_width = 0
        self._role_themes: dict[str, int | str] = {}
        self._text_theme: int | str | None = None
        self._thinking_header_theme: int | str | None = None

    @property
    def messages(self) -> list[tuple[str, str]]:
        """Return ``(role, raw_text)`` pairs for all message boxes."""
        return [(entry.role, entry.raw_text) for entry in self._messages]

    def current_text(self) -> str:
        """Return the raw text of the most recent message box.

        Returns
        -------
        str
            Current message text, or an empty string if no messages exist.
        """
        if not self._messages:
            return ""
        return self._messages[-1].raw_text

    def build(
        self,
        parent: int | str | None = None,
        width: int = -1,
        height: int = -1,
    ) -> str:
        """Create the scrollable conversation pane inside a container.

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

        dpg.add_child_window(**panel_kwargs)
        with dpg.theme() as text_theme:
            with dpg.theme_component(dpg.mvInputText):
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (0, 0, 0, 0))
                dpg.add_theme_color(dpg.mvThemeCol_Border, (0, 0, 0, 0))
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
        self._text_theme = text_theme

        for role, (bg_color, _) in _ROLE_COLORS.items():
            with dpg.theme() as box_theme:
                with dpg.theme_component(dpg.mvChildWindow):
                    dpg.add_theme_color(dpg.mvThemeCol_ChildBg, bg_color)
            self._role_themes[role] = box_theme

        _, thinking_header_color = _ROLE_COLORS["thinking"]
        thinking_bg, _ = _ROLE_COLORS["thinking"]
        with dpg.theme() as header_theme:
            with dpg.theme_component(dpg.mvCollapsingHeader):
                dpg.add_theme_color(dpg.mvThemeCol_Text, thinking_header_color)
                dpg.add_theme_color(dpg.mvThemeCol_Header, thinking_bg)
                dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (46, 52, 64, 255))
                dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, (56, 63, 78, 255))
        self._thinking_header_theme = header_theme

        with dpg.item_handler_registry(tag=self._handler_tag):
            dpg.add_item_resize_handler(callback=self._on_resize)
        dpg.bind_item_handler_registry(self._panel_tag, self._handler_tag)

        self._built = True
        for entry in self._messages:
            self._mount_message(entry)
        return self._panel_tag

    def start_message(self, role: str, text: str = "") -> str:
        """Spawn a new message box for ``role`` and return its box tag.

        Parameters
        ----------
        role : str
            Message author role (``"user"``, ``"agent"``, or ``"system"``).
        text : str, optional
            Initial text to place in the message box.

        Returns
        -------
        str
            Dear PyGui tag of the created message box.
        """
        self.finish_active()
        index = len(self._messages)
        is_thinking = role == "thinking"
        header_tag = f"{self._tag_prefix}_msg_{index}_header" if is_thinking else None
        spinner_tag = f"{self._tag_prefix}_msg_{index}_spinner" if is_thinking else None
        entry = _MessageEntry(
            role=role,
            box_tag=f"{self._tag_prefix}_msg_{index}",
            text_tag=f"{self._tag_prefix}_msg_{index}_text",
            header_tag=header_tag,
            spinner_tag=spinner_tag,
            raw_text=text,
            dirty=True,
            is_active=is_thinking,
        )
        self._messages.append(entry)
        if self._built:
            self._mount_message(entry)
        self._scroll_pending = True
        return entry.box_tag

    def finish_active(self) -> None:
        """Hide any active thinking spinner on existing message boxes."""
        for entry in self._messages:
            if not entry.is_active:
                continue
            entry.is_active = False
            if self._built and entry.spinner_tag is not None:
                dpg.configure_item(entry.spinner_tag, show=False)

    def append_to_current(self, text: str) -> None:
        """Append text to the most recent message box.

        Parameters
        ----------
        text : str
            Text fragment to append.
        """
        if not self._messages:
            self.start_message("agent", text)
            return
        entry = self._messages[-1]
        entry.raw_text += text
        entry.dirty = True
        self._scroll_pending = True

    def scroll_to_bottom(self) -> None:
        """Scroll to the bottom after layout updates for the current frame."""
        if self._scroll_pending and self._built:
            maximum = dpg.get_y_scroll_max(self._panel_tag)
            dpg.set_y_scroll(self._panel_tag, maximum, when=dpg.mvSetScrollFlags_Both)
            self._scroll_pending = False

    def update(self) -> None:
        """Reflow dirty message boxes to the current pane width."""
        if not self._built or not self._messages:
            return
        panel_width = int(dpg.get_item_rect_size(self._panel_tag)[0])
        if panel_width <= 0:
            return
        if panel_width != self._last_panel_width:
            for entry in self._messages:
                entry.dirty = True
            self._last_panel_width = panel_width

        line_height = dpg.get_text_size("Ag", font=self._font)[1]
        for entry in self._messages:
            if entry.header_tag is not None:
                is_open = bool(dpg.get_value(entry.header_tag))
                if not is_open:
                    if entry.last_open is not False:
                        dpg.configure_item(entry.box_tag, height=int(line_height + 24))
                        entry.last_open = False
                    continue
                if entry.last_open is False:
                    entry.dirty = True
                entry.last_open = True

            text_width = int(dpg.get_item_rect_size(entry.text_tag)[0])
            effective_width = text_width if text_width > 0 else max(120, panel_width - 48)
            wrap_width = max(120, effective_width - 12)
            if wrap_width == entry.wrap_width and not entry.dirty:
                continue

            wrapped = self._wrap_text(entry.raw_text, wrap_width)
            dpg.set_value(entry.text_tag, wrapped)
            line_count = wrapped.count("\n") + 1
            text_height = max(int(line_height + 12), int(line_height * line_count + 12))
            header_height = int(line_height + (10 if entry.header_tag is not None else 4))
            box_height = int(header_height + text_height + 20)
            dpg.configure_item(entry.text_tag, height=text_height)
            dpg.configure_item(entry.box_tag, height=box_height)
            entry.wrap_width = wrap_width
            entry.dirty = False

    def _mount_message(self, entry: _MessageEntry) -> None:
        """Create Dear PyGui widgets for a message box inside the pane."""
        header = _ROLE_LABELS.get(entry.role, entry.role.title())
        _, header_color = _ROLE_COLORS.get(entry.role, ((34, 38, 46, 255), (220, 220, 220, 255)))
        initial_height = 40 if entry.header_tag is not None else 64
        with dpg.child_window(
            tag=entry.box_tag,
            parent=self._panel_tag,
            width=-1,
            height=initial_height,
            border=True,
            no_scrollbar=True,
            no_scroll_with_mouse=True,
        ):
            if entry.header_tag is not None:
                with dpg.group(horizontal=True):
                    if entry.spinner_tag is not None:
                        dpg.add_loading_indicator(
                            tag=entry.spinner_tag,
                            radius=1.5,
                            thickness=1.5,
                            color=header_color,
                            secondary_color=(70, 95, 75, 255),
                            show=entry.is_active,
                        )
                    with dpg.collapsing_header(
                        label=header,
                        tag=entry.header_tag,
                        default_open=False,
                    ):
                        dpg.add_input_text(
                            label="",
                            tag=entry.text_tag,
                            default_value=entry.raw_text,
                            multiline=True,
                            readonly=True,
                            width=-1,
                            height=32,
                        )
                if self._thinking_header_theme is not None:
                    dpg.bind_item_theme(entry.header_tag, self._thinking_header_theme)
            else:
                dpg.add_text(header, color=header_color)
                dpg.add_input_text(
                    label="",
                    tag=entry.text_tag,
                    default_value=entry.raw_text,
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=32,
                )
        if entry.role in self._role_themes:
            dpg.bind_item_theme(entry.box_tag, self._role_themes[entry.role])
        if self._text_theme is not None:
            dpg.bind_item_theme(entry.text_tag, self._text_theme)

    def _wrap_text(self, text: str, max_width: int) -> str:
        """Insert display line breaks using the active font's pixel metrics.

        Parameters
        ----------
        text : str
            Original message text.
        max_width : int
            Maximum line width in pixels.

        Returns
        -------
        str
            Text wrapped at word boundaries.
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
        """Mark all message boxes dirty after the pane resizes.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Resize event data.
        user_data : Any
            Optional callback data.
        """
        for entry in self._messages:
            entry.dirty = True
