"""Mountable Dear ImGui conversation pane with per-turn Markdown message boxes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from imgui_bundle import imgui, imgui_md

_ROLE_LABELS = {
    "user": "You",
    "agent": "Model",
    "thinking": "Model (Thinking)",
    "system": "System",
}
_ROLE_COLORS = {
    "user": (imgui.ImVec4(0.14, 0.20, 0.29, 1.0), imgui.ImVec4(0.55, 0.76, 1.0, 1.0)),
    "agent": (imgui.ImVec4(0.13, 0.15, 0.18, 1.0), imgui.ImVec4(0.67, 0.88, 0.69, 1.0)),
    "thinking": (imgui.ImVec4(0.13, 0.15, 0.18, 1.0), imgui.ImVec4(0.67, 0.88, 0.69, 1.0)),
    "system": (imgui.ImVec4(0.17, 0.16, 0.13, 1.0), imgui.ImVec4(0.86, 0.76, 0.53, 1.0)),
}


def _draw_spinner(color: imgui.ImVec4) -> None:
    """Draw a compact rotating arc indicator."""
    size = imgui.get_frame_height()
    pos = imgui.get_cursor_screen_pos()
    imgui.dummy((size, size))
    center = imgui.ImVec2(pos.x + size * 0.5, pos.y + size * 0.5)
    radius = size * 0.34
    start = imgui.get_time() * 5.0
    draw_list = imgui.get_window_draw_list()
    draw_list.path_clear()
    draw_list.path_arc_to(center, radius, start, start + math.pi * 1.4, 16)
    draw_list.path_stroke(imgui.get_color_u32(color), 0, 2.0)


@dataclass
class _MessageEntry:
    """State and ImGui identifiers for a single message box."""

    role: str
    box_id: str
    raw_text: str = ""
    is_active: bool = False


class ConversationPane:
    """Mountable scrollable area containing per-turn Markdown message boxes."""

    def __init__(self, pane_id: str = "conversation_pane") -> None:
        """Initialize message state and ImGui identifier.

        Parameters
        ----------
        pane_id : str, optional
            ImGui child-window identifier for this pane.
        """
        self._pane_id = pane_id
        self._messages: list[_MessageEntry] = []
        self._scroll_pending = False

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

    def start_message(self, role: str, text: str = "") -> str:
        """Spawn a new message box for ``role`` and return its box identifier.

        Parameters
        ----------
        role : str
            Message author role (``"user"``, ``"agent"``, ``"thinking"``, or ``"system"``).
        text : str, optional
            Initial text to place in the message box.

        Returns
        -------
        str
            Identifier of the created message box.
        """
        self.finish_active()
        index = len(self._messages)
        entry = _MessageEntry(
            role=role,
            box_id=f"{self._pane_id}_msg_{index}",
            raw_text=text,
            is_active=(role == "thinking"),
        )
        self._messages.append(entry)
        self._scroll_pending = True
        return entry.box_id

    def finish_active(self) -> None:
        """Stop any active thinking spinner on existing message boxes."""
        for entry in self._messages:
            entry.is_active = False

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
        self._messages[-1].raw_text += text
        self._scroll_pending = True

    def render(self, width: float = -1.0, height: float = -156.0) -> None:
        """Render the scrollable pane and all message boxes for the current frame.

        Parameters
        ----------
        width : float, optional
            Child window width passed to Dear ImGui.
        height : float, optional
            Child window height passed to Dear ImGui.
        """
        if imgui.begin_child(self._pane_id, (width, height), imgui.ChildFlags_.borders):
            box_flags = imgui.ChildFlags_.borders | imgui.ChildFlags_.auto_resize_y
            box_win_flags = (
                imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
            )
            for entry in self._messages:
                bg_color, header_color = _ROLE_COLORS.get(
                    entry.role,
                    (imgui.ImVec4(0.13, 0.15, 0.18, 1.0), imgui.ImVec4(0.86, 0.86, 0.86, 1.0)),
                )
                header_label = _ROLE_LABELS.get(entry.role, entry.role.title())
                imgui.push_style_color(imgui.Col_.child_bg, bg_color)
                if imgui.begin_child(entry.box_id, (-1.0, 0.0), box_flags, box_win_flags):
                    if entry.role == "thinking":
                        if entry.is_active:
                            _draw_spinner(header_color)
                            imgui.same_line()
                        imgui.push_style_color(imgui.Col_.text, header_color)
                        imgui.push_style_color(imgui.Col_.header, bg_color)
                        imgui.push_style_color(
                            imgui.Col_.header_hovered, imgui.ImVec4(0.18, 0.20, 0.25, 1.0)
                        )
                        imgui.push_style_color(
                            imgui.Col_.header_active, imgui.ImVec4(0.22, 0.25, 0.31, 1.0)
                        )
                        is_open = imgui.collapsing_header(
                            f"{header_label}##{entry.box_id}",
                            imgui.TreeNodeFlags_.none,
                        )
                        imgui.pop_style_color(4)
                        if is_open and entry.raw_text:
                            imgui_md.render(entry.raw_text)
                    else:
                        imgui.text_colored(header_color, header_label)
                        if entry.raw_text:
                            imgui_md.render(entry.raw_text)
                imgui.end_child()
                imgui.pop_style_color()

            if self._scroll_pending:
                imgui.set_scroll_here_y(1.0)
                self._scroll_pending = False
        imgui.end_child()
