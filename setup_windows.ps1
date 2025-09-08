# Create and activate conda environment
conda create -n commatest python=3.10 -y
conda activate commatest

# Detect OS and select the right requirements file
$platform = $env:OS
if ($platform -eq "Windows_NT") {
    $os = "windows"
} elseif ($IsLinux) {
    $os = "linux"
} else {
    Write-Error "Unsupported OS: $platform"
    exit 1
}

Write-Host "Installing dependencies for $os..."
pip install -r "requirements_$os.txt"

# Define directory paths
$padUfesDir = "images\PAD_UFES"
$imagesDir = "$padUfesDir\images"
New-Item -ItemType Directory -Force -Path $imagesDir | Out-Null

# Define ZIP URLs and filenames
$zipUrls = @(
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/1cc2f71f-20a2-412d-b746-a9b9bc20c966/file_downloaded",
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/559a60ed-5504-475d-996c-6a8bc253b5e7/file_downloaded",
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/34dcdf8e-e5f1-4b35-aa0b-5135051ff852/file_downloaded"
)

# Download, extract, move, and clean
for ($i = 0; $i -lt $zipUrls.Length; $i++) {
    $zipFile = "$padUfesDir\imgs_part_$($i+1).zip"
    $tempExtractDir = "$padUfesDir\temp_extract_$($i+1)"

    # Download the ZIP
    Invoke-WebRequest -Uri $zipUrls[$i] -OutFile $zipFile

    # Create temp extract directory
    New-Item -ItemType Directory -Force -Path $tempExtractDir | Out-Null

    # Extract ZIP
    Expand-Archive -Path $zipFile -DestinationPath $tempExtractDir -Force

    # Move extracted contents to imagesDir
    Get-ChildItem -Path "$tempExtractDir\*" -Recurse | Move-Item -Destination $imagesDir -Force

    # Clean up
    Remove-Item -Recurse -Force $tempExtractDir
    Remove-Item -Force $zipFile
}
