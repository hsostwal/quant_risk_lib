"""
run.py
======
Launcher for quant_risk_lib.

Run this from ANY directory — it handles the path automatically.

Usage:
    python run.py              # full demo + tests
    python run.py --test       # tests only
    python run.py --quick      # demo only, no tests
"""

import sys
import os

# This file lives inside quant_risk_lib/.
# We need to add the PARENT of quant_risk_lib/ to sys.path
# so that 'import quant_risk_lib' resolves correctly.
_THIS_FILE  = os.path.abspath(__file__)
_LIB_DIR    = os.path.dirname(_THIS_FILE)    # .../quant_risk_lib/
_PARENT_DIR = os.path.dirname(_LIB_DIR)      # .../  (contains quant_risk_lib/)

if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from quant_risk_lib.main import main
main()
