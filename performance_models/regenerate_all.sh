#!/bin/bash

# Script to regenerate all performance models with updated generate.py

# Activate virtual environment
source /home/re/ma-audit/.venv/bin/activate

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Output directory
OUTPUT_DIR="out"

# Find all subdirectories in out/ that contain both a .csv and .xml file
for dir in "$OUTPUT_DIR"/*/; do
    software_name=$(basename "$dir")

    # Find CSV and XML files in this directory
    csv_file=$(find "$dir" -maxdepth 1 -name "*.csv" | head -n 1)
    xml_file=$(find "$dir" -maxdepth 1 -name "*.xml" | head -n 1)

    if [ -n "$csv_file" ] && [ -n "$xml_file" ]; then
        echo "================================================"
        echo "Processing: $software_name"
        echo "  CSV: $csv_file"
        echo "  XML: $xml_file"
        echo "================================================"

        # Run generate.py for this software
        python generate.py --csv "$csv_file" --xml "$xml_file" --output-dir "$OUTPUT_DIR"

        if [ $? -eq 0 ]; then
            echo "✓ Successfully generated performance model for $software_name"
        else
            echo "✗ Failed to generate performance model for $software_name"
        fi
        echo ""
    else
        echo "Skipping $software_name (missing CSV or XML file)"
    fi
done

echo "================================================"
echo "All performance models regenerated!"
echo "================================================"
