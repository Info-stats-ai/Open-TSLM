#
# This source file is part of the OpenTSLM open-source project
#
# SPDX-FileCopyrightText: 2025 OpenTSLM Project
#
# SPDX-License-Identifier: MIT
#

# constants.py

import os

# Path to this file's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to raw data directory
RAW_DATA = os.path.join(BASE_DIR, "..", "..", "data")
