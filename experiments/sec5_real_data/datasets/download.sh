#!/bin/bash
# Download the raw data of the six Section 5 datasets into $PARADEAL_RAW (default <repo>/data/raw).
#   bash experiments/sec5_real_data/datasets/download.sh [RAW_DIR]
# About 30 MB. Sources (cited in Section 5.2 and Appendix K of the paper):
#   Diabetes 130-US Hospitals 1999-2008  UCI Machine Learning Repository, dataset 296
#                                        https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
#   Communities and Crime                UCI Machine Learning Repository, dataset 183
#                                        https://archive.ics.uci.edu/dataset/183/communities+and+crime
#   Air Quality                          UCI Machine Learning Repository, dataset 360
#                                        https://archive.ics.uci.edu/dataset/360/air+quality
#   NHANES 2015-16 (_I) and 2017-18 (_J) CDC / NCHS, https://wwwn.cdc.gov/nchs/nhanes/
#   Weather prediction dataset           Huber et al. (2021), Zenodo, doi:10.5281/zenodo.4770937
# The SHA-256 sums of the files used in the paper are checked at the end (datasets/raw_sha256.txt).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
RAW="${1:-${PARADEAL_RAW:-${PARADEAL_DATA:-$REPO/data}/raw}}"
mkdir -p "$RAW"/{diabetes,crime,airquality,nhanes,weather_huber}
get() { [ -s "$2" ] || curl -fsSL --retry 3 -o "$2" "$1"; }

UCI=https://archive.ics.uci.edu/static/public
get "$UCI/296/diabetes+130-us+hospitals+for+years+1999-2008.zip" "$RAW/diabetes.zip"
get "$UCI/183/communities+and+crime.zip" "$RAW/crime.zip"
get "$UCI/360/air+quality.zip" "$RAW/airquality.zip"
unzip -oq "$RAW/diabetes.zip" diabetic_data.csv IDS_mapping.csv -d "$RAW/diabetes"
unzip -oq "$RAW/crime.zip" communities.data communities.names -d "$RAW/crime"
unzip -oq "$RAW/airquality.zip" AirQualityUCI.csv -d "$RAW/airquality"

get "https://zenodo.org/records/4770937/files/weather_prediction_dataset.csv?download=1" \
    "$RAW/weather_huber/weather_prediction_dataset.csv"

NH=https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public
for f in DEMO BPX BMX CBC BIOPRO GHB HDL HSCRP PBCD COT ALB_CR; do
  get "$NH/2015/DataFiles/${f}_I.xpt" "$RAW/nhanes/${f}_I.xpt"
  get "$NH/2017/DataFiles/${f}_J.xpt" "$RAW/nhanes/${f}_J.xpt"
done

cd "$RAW"
if sha256sum --quiet -c "$HERE/raw_sha256.txt"; then
  echo "all raw files match the ones used in the paper"
else
  echo "WARNING: some files differ from the ones used in the paper (see above);" \
       "a source may have been updated." >&2
fi
echo "raw data in $RAW"
