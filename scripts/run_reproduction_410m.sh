#!/bin/bash
# DRAI V1: Run the exploratory story comprehension benchmark
#
# This script runs the story comprehension benchmark on pythia-410m
# Completion is not evidence of a particular accuracy improvement.

set -e  # Exit on error

echo "=============================================="
echo "DRAI V1 - Reproduction Script"
echo "=============================================="
echo ""
echo "This will:"
echo "  1. Check dependencies"
echo "  2. Run pythia-410m benchmark"
echo "  3. Save measured results for review"
echo ""
echo "Runtime depends on hardware and dependencies; CI has a 45-minute limit."
echo "=============================================="
echo ""

# Check if we're in the right directory
if [ ! -f "benchmarks/story_comprehension_410m/run.py" ]; then
    echo "ERROR: Must run from project root directory"
    echo "Usage: bash scripts/run_reproduction_410m.sh"
    exit 1
fi

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found"
    exit 1
fi

# Check dependencies
echo "[1/3] Checking dependencies..."
python3 -c "import torch, transformers" 2>/dev/null || {
    echo "ERROR: Missing dependencies"
    echo "Install with: pip install -r requirements.txt"
    exit 1
}
echo "  ✓ Dependencies OK"
echo ""

# Run benchmark
echo "[2/3] Running exploratory benchmark..."
echo ""
cd benchmarks/story_comprehension_410m
python3 run.py

echo ""
echo "Benchmark process completed. Review measured results at:"
echo "  benchmarks/story_comprehension_410m/results/v1_final/comparison.json"
echo "Process completion does not validate an improvement or reproduce the historical +3.3% result."
