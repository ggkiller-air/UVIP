"""Package containing task implementations for various robotic environments."""

import os

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##


# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils", "mdp"]
if os.environ.get("TABERO_LIBERO_ONLY") == "1":
    _BLACKLIST_PKGS += ["factory", "articulated"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)
