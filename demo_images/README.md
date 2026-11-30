# Presentation images

Run the final notebook cell, select **Upload image**, and choose a PNG from this folder. Copy the matching question below and click **Predict answer**.

| Image | Test tile | Question to ask | Official answer | Model prediction |
|---|---:|---|---|---|
| [01_water_presence.png](01_water_presence.png) | 242 | Is a water area present? | yes | yes |
| [02_rural_scene.png](02_rural_scene.png) | 285 | Is it a rural or an urban area | rural | rural |
| [03_grass_count_correct.png](03_grass_count_correct.png) | 305 | What is the amount of large grass areas? | 101–1000 | 101–1000 |
| [04_grass_count_error.png](04_grass_count_error.png) | 272 | How many large grass areas are there? | 11–100 | 101–1000 |
| [05_commercial_building.png](05_commercial_building.png) | 265 | Is a medium commercial building present? | yes | yes |
| [06_scrubs_vs_buildings.png](06_scrubs_vs_buildings.png) | 235 | Are there more scrubs than residential buildings? | yes | no |
| [07_water_vs_buildings.png](07_water_vs_buildings.png) | 296 | Are there less water areas than commercial buildings? | yes | no |
| [08_rural_urban_error.png](08_rural_urban_error.png) | 309 | Is it a rural or an urban area | rural | urban |
| [09_square_building_error.png](09_square_building_error.png) | 310 | Is a square building present? | yes | no |

The uploaded images appear without official labels in the demo. Use this table to compare the prediction with the official answer.

Source: Sentinel-2 RGB imagery from the official [RSVQA-LR release](https://doi.org/10.5281/zenodo.6344334), test split. Each tile was converted to PNG with the same RGB pixels.
