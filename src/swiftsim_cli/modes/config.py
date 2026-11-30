"""Config mode for configuring the active SWIFT profile."""

import argparse
import shlex

from swiftsim_cli.profile import (
    ProfileError,
    get_profile,
    load_store,
    save_store,
)
from swiftsim_cli.swiftsim_dir import (
    _run_command_in_swift_dir,
    configure_profile,
    ensure_configure_script,
    get_swiftsim_dir,
    validate_configure_flags,
)
from swiftsim_cli.utilities.messages import warn

# Preset flag -> (description, configure options)
PRESETS: dict[str, tuple[str, list[str]]] = {
    "--debug-build": (
        "debug",
        [
            "--enable-debug",
            "--enable-debugging-checks",
            "--disable-optimization",
        ],
    ),
    "--performance": (
        "performance (IPO, tbbmalloc, ParMETIS; for any run)",
        ["--enable-ipo", "--with-tbbmalloc", "--with-parmetis"],
    ),
    "--eagle": (
        "EAGLE",
        [
            "--with-subgrid=EAGLE",
            "--with-hydro=sphenix",
            "--with-kernel=wendland-C2",
            "--enable-ipo",
            "--with-tbbmalloc",
            "--with-parmetis",
        ],
    ),
    "--eaglexl": (
        "EAGLE-XL",
        [
            "--with-subgrid=EAGLE-XL",
            "--with-hydro=sphenix",
            "--with-kernel=wendland-C2",
            "--enable-ipo",
            "--with-tbbmalloc",
            "--with-parmetis",
        ],
    ),
}

# Presets that set the same options differently
EXCLUSIVE_PRESETS = ("--eagle", "--eaglexl")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments for configuring SWIFT itself."""
    parser.epilog = (
        "Any other --<option>[=value] flags and VAR=value assignments are "
        "passed to ./configure after being checked against its options "
        "(list them with --list-options)."
    )
    parser.add_argument(
        "--list-options",
        action="store_true",
        help="List the available ./configure options (./configure --help) "
        "and exit.",
    )
    exclusive = parser.add_mutually_exclusive_group()
    for flag, (what, opts) in PRESETS.items():
        target = exclusive if flag in EXCLUSIVE_PRESETS else parser
        target.add_argument(
            flag,
            action="store_true",
            help=f"Configure using the preset {what} options "
            f"({' '.join(opts)}).",
        )
    parser.add_argument(
        "--preset",
        action="append",
        default=None,
        metavar="NAME",
        help="Add the flags of a preset saved with --save-preset "
        "(repeatable; the built-in presets work by name too, e.g. eagle).",
    )
    parser.add_argument(
        "--save-preset",
        default=None,
        metavar="NAME",
        help="Save this command's flags (presets and options) as preset "
        "NAME, for any profile, instead of configuring.",
    )


def merge_flags(opts: list[str]) -> list[str]:
    """Drop repeated configure flags; a later value for an option wins.

    Args:
        opts: The flags in order (presets first, then the user's).

    Returns:
        The flags with one entry per option, warning about overrides.
    """
    merged: dict[str, str] = {}
    for opt in opts:
        key = opt.split("=", 1)[0]
        old = merged.get(key)
        if old == opt:
            continue
        if old is not None:
            warn(f"{opt} overrides {old}")
            del merged[key]
        merged[key] = opt
    return list(merged.values())


def run(args: argparse.Namespace) -> None:
    """Execute the config mode.

    The presets and any extra ``--<option>`` flags become the active
    profile's configure flags (validated against ``./configure --help``).
    With no presets or flags, the profile is reconfigured with its stored
    flags.

    Args:
        args: The parsed arguments from the command line.
    """
    if args.list_options:
        show_config_options()
        return
    opts = [
        opt
        for flag, (_, preset) in PRESETS.items()
        if getattr(args, flag[2:].replace("-", "_"))
        for opt in preset
    ]
    for name in args.preset or []:
        opts.extend(preset_flags(name))
    opts.extend(args.options)
    if args.save_preset:
        save_preset(args.save_preset, merge_flags(opts))
        return
    config_swiftsim(opts=merge_flags(opts) or None)


def preset_flags(name: str) -> list[str]:
    """The flags of a saved preset, or of a built-in one by name.

    Raises:
        ProfileError: If there is no such preset.
    """
    saved = load_store().presets
    if name in saved:
        return saved[name]
    if f"--{name}" in PRESETS:
        return PRESETS[f"--{name}"][1]
    raise ProfileError(
        f"unknown preset '{name}'; saved presets: "
        + (", ".join(sorted(saved)) or "none")
        + "; built-in: "
        + ", ".join(flag[2:] for flag in PRESETS)
    )


def save_preset(name: str, flags: list[str]) -> None:
    """Save configure flags as a named preset (checked, not configured).

    Raises:
        ProfileError: If there are no flags, the name is a built-in
            preset, or a flag is unknown to the profile's configure.
    """
    if not flags:
        raise ProfileError(f"give the flags to save as preset '{name}'")
    if f"--{name}" in PRESETS:
        raise ProfileError(f"'{name}' is a built-in preset; pick another name")
    profile = get_profile()
    worktree = get_swiftsim_dir(profile.worktree)
    ensure_configure_script(worktree)
    validate_configure_flags(flags, worktree, profile.name)
    store = load_store()
    replaced = name in store.presets
    store.presets[name] = flags
    save_store(store)
    print(
        f"{'Replaced' if replaced else 'Saved'} preset '{name}': "
        f"{shlex.join(flags)} (use: swift-cli config --preset {name})"
    )


def config_swiftsim(opts: list[str] | None = None) -> None:
    """Configure the active profile's worktree.

    Args:
        opts: Flags for ``./configure``; these replace the profile's stored
            configure flags. If None, the stored flags are used.

    Raises:
        ProfileError: If a flag is unknown or configure fails.
    """
    configure_profile(get_profile(), opts)


def show_config_options() -> None:
    """Show the configure options for the active profile's worktree."""
    swift_dir = get_swiftsim_dir()
    ensure_configure_script(swift_dir)
    _run_command_in_swift_dir(["./configure", "--help"], swift_dir)
