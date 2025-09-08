#!/bin/bash

# Create and activate conda environment
conda create -n commatest python=3.10 -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate commatest

# Detect OS and select the right requirements file
platform=$(uname)
if [[ "$platform" == "Linux" ]]; then
    os="linux"
elif [[ "$platform" =~ MINGW|MSYS|CYGWIN ]]; then
    os="windows"
else
    echo "Unsupported OS: $platform" >&2
    exit 1
fi

echo "Installing dependencies for $os..."
pip install -r "requirements_${os}.txt"

# Define directory paths
padUfesDir="images/PAD_UFES"
imagesDir="$padUfesDir/images"
mkdir -p "$imagesDir"

# Define ZIP URLs and filenames
zipUrls=(
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/1cc2f71f-20a2-412d-b746-a9b9bc20c966/file_downloaded"
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/559a60ed-5504-475d-996c-6a8bc253b5e7/file_downloaded"
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/34dcdf8e-e5f1-4b35-aa0b-5135051ff852/file_downloaded"
)

# Download, extract, move, and clean
for i in "${!zipUrls[@]}"; do
    zipFile="$padUfesDir/imgs_part_$((i+1)).zip"
    tempExtractDir="$padUfesDir/temp_extract_$((i+1))"

    # Download the ZIP
    curl -L "${zipUrls[$i]}" -o "$zipFile"

    # Create temp extract directory
    mkdir -p "$tempExtractDir"

    # Extract ZIP
    unzip -q "$zipFile" -d "$tempExtractDir"

    # Move extracted contents to imagesDir
    find "$tempExtractDir" -type f -exec mv -f {} "$imagesDir" \;

    # Clean up
    rm -rf "$tempExtractDir"
    rm -f "$zipFile"
done
