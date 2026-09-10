"""Run key AgroVision regression tests quickly (pytest on tests/)."""
import sys, os, subprocess
import pytest

# Exclude tests that require external API keys or running Neo4j if not available
EXCLUDE_MARKERS = "slow or integration or external or real or live or neo4j_needed or gemini_needed or openrouter_needed or weather_needed"
EXCLUDE_FILES = [
    "tests/test_real_gemini_integration.py",
    "tests/test_real_openrouter_integration.py",
    "tests/test_openrouter_provider.py",
    "tests/test_weather_service.py",
    "tests/test_llm_generation.py",  # Needs Gemini API key
    "tests/test_end_to_end_recommendation.py",  # May need full chain
]
argv = [
    "tests/",
    "--ignore=" + ",".join(EXCLUDE_FILES),
    "-x",
    "--tb=short",
    "-q",
    "--no-header",
    "-p", "no:warnings",
    "--maxfail=3",
]
# Run via pytest
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.exit(pytest.main(argv))
