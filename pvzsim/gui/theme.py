"""Shared visual tokens and ttk styles for the desktop workspace."""

from __future__ import annotations

import tkinter as tk
from tkinter import font, ttk


COLORS = {
    "page": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "ink": "#0F172A",
    "muted": "#475569",
    "faint": "#64748B",
    "blue": "#2563EB",
    "blue_soft": "#EFF6FF",
    "teal": "#0D9488",
    "teal_soft": "#F0FDFA",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
    "orange": "#EA580C",
    "orange_soft": "#FFF7ED",
    "red": "#DC2626",
    "red_soft": "#FEF2F2",
    "green": "#16A34A",
    "green_soft": "#F0FDF4",
    "violet": "#7C3AED",
}


def typeface(widget: tk.Misc, size: int = 10, *, mono: bool = False, bold: bool = False) -> tuple:
    """Return a sized font for Canvas text with the same family as the workspace."""
    family = font.nametofont("TkFixedFont" if mono else "TkDefaultFont", root=widget).actual("family")
    return str(family), size, "bold" if bold else "normal"


def install_theme(root: tk.Tk) -> None:
    c = COLORS
    installed = {name.casefold(): name for name in font.families(root=root)}

    def preferred(names: tuple[str, ...], fallback: str) -> str:
        return next((installed[name.casefold()] for name in names if name.casefold() in installed), fallback)

    ui = preferred(("Inter", "Inter Variable", "Segoe UI", "SF Pro Text", "DejaVu Sans"),
                   font.nametofont("TkDefaultFont", root=root).actual("family"))
    mono = preferred(("JetBrains Mono", "Consolas", "Menlo", "DejaVu Sans Mono"),
                     font.nametofont("TkFixedFont", root=root).actual("family"))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkFixedFont"):
        named = font.nametofont(name, root=root)
        family = mono if name == "TkFixedFont" else ui
        named.configure(family=family, size=10)

    root.configure(background=c["page"])
    root.option_add("*TCombobox*Listbox.font", "TkDefaultFont")
    root.option_add("*TCombobox*Listbox.selectBackground", c["blue"])
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=c["surface"], foreground=c["ink"], font="TkDefaultFont")
    style.configure("Page.TFrame", background=c["page"])
    style.configure("Surface.TFrame", background=c["surface"])
    style.configure("TLabel", background=c["surface"])
    style.configure("Title.TLabel", font=(ui, 13, "bold"))
    style.configure("Heading.TLabel", font=(ui, 11, "bold"))
    style.configure("Muted.TLabel", foreground=c["muted"])
    style.configure("Caption.TLabel", foreground=c["faint"], font=(ui, 9))
    style.configure("Error.TLabel", foreground="#B91C1C")
    style.configure("Mono.TLabel", font="TkFixedFont")
    style.configure("Page.TLabel", background=c["page"], foreground=c["muted"])
    style.configure("Page.Title.TLabel", background=c["page"], font=(ui, 14, "bold"))
    style.configure("Page.Clock.TLabel", background=c["page"], font=(mono, 12, "bold"))
    style.configure("Eyebrow.TLabel", background=c["page"], foreground=c["faint"], font=(ui, 8, "bold"))
    style.configure("InfoBadge.TLabel", background=c["blue_soft"], foreground="#1D4ED8", font=(mono, 9), padding=(7, 3))
    style.configure("SuccessBadge.TLabel", background=c["green_soft"], foreground="#166534", font=(mono, 9), padding=(7, 3))
    style.configure("IdleBadge.TLabel", background=c["page"], foreground=c["muted"], font=(mono, 9), padding=(7, 3))
    style.configure("TSeparator", background=c["border"])
    style.configure("TPanedwindow", background=c["page"])
    style.configure("Sash", sashthickness=12, gripcount=0)

    for name, bg, fg, border, hover, pressed, padding in (
        ("TButton", c["surface"], c["ink"], c["border"], c["page"], "#F1F5F9", (10, 6)),
        ("Accent.TButton", c["blue"], c["surface"], c["blue"], "#1D4ED8", "#1E40AF", (13, 7)),
        ("Tab.TButton", c["page"], c["muted"], c["border"], "#F1F5F9", "#E2E8F0", (7, 5)),
        ("Active.Tab.TButton", c["blue_soft"], "#1D4ED8", "#BFDBFE", "#DBEAFE", "#BFDBFE", (7, 5)),
        ("Compact.TButton", c["surface"], c["muted"], c["border"], c["page"], "#F1F5F9", (7, 3)),
    ):
        style.configure(name, anchor="center", padding=padding, background=bg, foreground=fg,
                        bordercolor=border, lightcolor=bg, darkcolor=bg, focusthickness=1)
        disabled_bg, disabled_fg, disabled_border = (
            (bg, c["muted"], border) if name == "Active.Tab.TButton" else (c["page"], c["faint"], c["border"])
        )
        style.map(name, background=[("disabled", disabled_bg), ("pressed", pressed), ("active", hover)],
                  foreground=[("disabled", disabled_fg), ("!disabled", fg)],
                  bordercolor=[("disabled", disabled_border), ("focus", c["blue"]), ("!disabled", border)],
                  lightcolor=[("!disabled", bg)], darkcolor=[("!disabled", bg)])

    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, padding=(7, 4), fieldbackground=c["surface"], background=c["surface"],
                        bordercolor=c["border"], lightcolor=c["surface"], darkcolor=c["surface"],
                        selectbackground=c["blue"], selectforeground=c["surface"], arrowcolor=c["muted"])
        style.map(name, bordercolor=[("invalid", c["red"]), ("focus", c["blue"]), ("!focus", c["border"])],
                  fieldbackground=[("disabled", c["page"]), ("readonly", c["surface"])])

    style.configure("TCheckbutton", indicatorcolor=c["surface"], indicatormargin=(0, 0, 5, 0))
    style.map("TCheckbutton", indicatorcolor=[("selected", c["blue_soft"]), ("!selected", c["surface"])],
              background=[("active", c["surface"])], foreground=[("disabled", c["faint"])])
    style.configure("TLabelframe", bordercolor=c["border"], lightcolor=c["surface"], darkcolor=c["surface"])
    style.configure("TLabelframe.Label", foreground=c["muted"], font=(ui, 9, "bold"))

    # Match clam's bevel colors to the fill so only the light outline remains.
    notebook = "Inspector.TNotebook"
    style.configure(notebook, bordercolor=c["border"], lightcolor=c["surface"], darkcolor=c["surface"])
    style.map(notebook, background=[("", c["surface"])])
    tab = f"{notebook}.Tab"
    tab_background = [
        ("disabled", c["page"]), ("selected", c["blue_soft"]), ("active", c["surface"]), ("", c["page"]),
    ]
    style.configure(tab, bordercolor=c["border"])
    style.map(tab, background=tab_background, lightcolor=tab_background, darkcolor=tab_background,
              foreground=[("disabled", c["faint"]), ("selected", c["blue"]), ("active", c["ink"]), ("", c["muted"])])

    style.configure("Treeview", fieldbackground=c["surface"], bordercolor=c["border"], rowheight=25)
    style.configure("Treeview.Heading", background=c["page"], relief="flat", font=(ui, 9, "bold"), padding=4)
    style.map("Treeview", background=[("selected", c["blue_soft"])], foreground=[("selected", "#1D4ED8")])
    style.configure("Vertical.TScrollbar", background="#CBD5E1", troughcolor=c["page"],
                    bordercolor=c["surface"], arrowcolor=c["faint"], width=12)
    style.configure("Horizontal.TProgressbar", background=c["blue"], troughcolor=c["blue_soft"],
                    bordercolor=c["blue_soft"], lightcolor=c["blue"], darkcolor=c["blue"])


def surface(master: tk.Misc) -> tk.Frame:
    """White surface with a one-pixel outline, independent of native theme borders."""
    return tk.Frame(master, background=COLORS["surface"], highlightthickness=1,
                    highlightbackground=COLORS["border"], highlightcolor=COLORS["border"])


def rule(master: tk.Misc) -> tk.Frame:
    """A one-pixel divider without the native theme's dark bevel."""
    return tk.Frame(master, height=1, background=COLORS["border"], borderwidth=0, highlightthickness=0)
