# Data sources and availability

The repository contains analysis source, aggregate result summaries and input inventories, not a complete set of independently executable research inputs. The following official source links are supplied to support future access and citation. Use the exact original granules, versions, spatial processing and hashes documented by the study; do not silently substitute another acquisition/version.

| Data source | Access / citation | Role and limits |
|---|---|---|
| NASA EMIT L2A Surface Reflectance and Uncertainty 60 m V002 | https://doi.org/10.5067/EMIT/EMITL2ARFL.002 ; https://search.earthdata.nasa.gov/ | Sungun acquisition 2024-10-08, 06:03:33 UTC (recorded reflectance granule prefix `EMIT_L2A_RFL_002_20241008T060333`). Exact scene and associated mask/uncertainty versions must follow the original preparation records. |
| NASA EMIT L2B Estimated Mineral Identification and Band Depth and Uncertainty | https://doi.org/10.5067/EMIT/EMITL2BMIN.001 ; https://search.earthdata.nasa.gov/ | Official V001 product collection; same-scene complementary comparison only. Confirm exact granule/version against the retained R35 alignment input before reproduction. |
| USGS Spectral Library Version 7 | https://doi.org/10.5066/F7RR1WDJ ; accompanying report https://doi.org/10.3133/ds1035 | Reference spectra and candidate selection. Refer to original source records and library processing rules. |
| Copernicus DEM GLO-90 | https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM | Terrain sensitivity; exact original N38 E046 tile is identified by its hash in `Input_Manifest.csv`. Follow provider terms and attribution. |
| Mapzen Skadi elevation tile | https://s3.amazonaws.com/elevation-tiles-prod/skadi/N38/N38E046.hgt.gz | Terrain cross-check; compressed input SHA-256 is documented in `Input_Manifest.csv`. Confirm provenance and terms before redistribution. |
| OpenStreetMap context data | https://www.openstreetmap.org/copyright | Source data where used: © OpenStreetMap contributors; the extracted OSM file is not included. |

## Study-generated and privately retained inputs
See `Input_Manifest.csv` for the required revision inputs and available checksums, and `Historical_Input_Inventory.csv` for selected historical inputs known to exist in the original project inventory. The original processed-result archive and compact revision archive are not bundled here. Deposit eligible study-generated processed inputs in an appropriate research-data repository following rights and privacy review; add the actual data DOI after deposit. At this stage this software-and-summary archive does not establish that all data supporting the manuscript are publicly available. Any real access restriction must be explained accurately to the journal. No independent field ground truth is included because it was not collected/available for this study.
