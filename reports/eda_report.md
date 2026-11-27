# ScanSentinel POC Data Exploration Report

## 1. Overview & Integrity Checks
- **Total manifest rows:** 1200
- **Valid readable images:** 1200
- **Standardized POC resolution:** 224x224 (saved in data\processed\poc_224)
- **Missing labels:** 0
- **Missing image files:** 0
- **Corrupt image files:** 0
- **Exact duplicate images (MD5):** 0
- **Near/perceptual duplicate images (aHash):** 647

## 2. Class Distribution (level)
| Class | Image Count |
| --- | --- |
| 0 | 240 |
| 1 | 240 |
| 2 | 240 |
| 3 | 240 |
| 4 | 240 |

## 3. Stratum Distribution (_stratum)
| Stratum | Image Count |
| --- | --- |
| sev0 | 240 |
| sev1 | 240 |
| sev2 | 240 |
| sev3 | 240 |
| sev4 | 240 |

## 4. Image Formats & Original Dimensions
- **Formats:** JPEG: 1200
- **Original dimensions (W×H):** 1024x683: 778, 1024x768: 247, 1024x679: 87, 1024x681: 39, 1024x684: 27, 1024x677: 13, 1024x682: 6, 1024x913: 2, 1024x779: 1

## 5. Artifacts Generated
- Distribution chart: reports\class_distribution.png
- Metadata audit table: reports\poc_metadata_audit.csv
- JSON summary: reports\eda_summary.json