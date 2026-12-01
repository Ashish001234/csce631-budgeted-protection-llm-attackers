"""File-based check avoids Windows PowerShell's python -c quote stripping."""
import openai
import httpx2
import numpy
import scipy
from zoneinfo import ZoneInfo

ZoneInfo("America/Chicago")
print("PA2 packages and America/Chicago timezone are available.")
