import matplotlib

# Headless backend for every test. Without it, Windows (and macOS) runners pick
# a GUI backend and each plot opens a real Tk window, which can fail on CI
# (e.g. Tcl intermittently failing to read its init.tcl on Windows runners).
matplotlib.use("Agg")
