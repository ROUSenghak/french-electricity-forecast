# Geographic raw data

`adminexpress-cog-2024-regions.geojson` is the IGN ADMIN EXPRESS COG 2024 region layer,
requested from the Géoplateforme WFS in EPSG:4326. It contains all 18 French regions. Join RTE
regional data through `code_insee_region = properties.insee_reg`; the 12 RTE codes all match.

Corse and the five overseas regions have polygons in this file but no observations in the RTE
regional éCO2mix extract used by this project.

The dashboard's France map uses a simplified copy committed at
`src/powercast/dashboard/assets/france_regions.json`. It was built on 2026-12-14 from the
Géoplateforme WFS layer `ADMINEXPRESS-COG.LATEST:region` (EPSG:4326), whose properties are
`code_insee` and `nom_officiel`; they were renamed to `insee_reg` and `nom` before calling
`prepare_map`.
