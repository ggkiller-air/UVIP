##
# Configuration for different robot assets.
##

import os

from .franka import *

if os.environ.get("TABERO_LIBERO_ONLY") != "1":
    from .ur10e import *
