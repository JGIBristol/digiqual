import os
import sys

# Briefcase doesn't set sys.frozen. Setting it makes multiprocessing spawn
# workers as `<app exe> --multiprocessing-fork ...` (the app executable can't
# run `-c` code like python.exe can), which digiqual.gui.launcher.main() then
# routes to the worker code instead of opening another window.
sys.frozen = True

# Since Briefcase 0.4.8, sys.executable is "" unless allow_subprocesses is set,
# so multiprocessing has nothing to launch. Point it back at the app binary.
sys.executable = os.path.abspath(sys.orig_argv[0])

from digiqual.gui.launcher import main  # noqa: E402 - must follow the sys setup above

if __name__ == "__main__":
    main()
