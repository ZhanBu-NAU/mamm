# Data

One directory per dataset, holding the two tables the code reads:

    data/FilmTrust/     edges.csv             preferences_full.csv
    data/LastFM/        edges.csv             preferences_full.csv
    data/Ciao/          edges.csv             preferences_full.csv
    data/Yelp/          edges.csv.gz          preferences_full.csv.gz

`edges.csv` holds one directed trust arc per row (`source,target`);
`preferences_full.csv` holds one expressed rating per row
(`node,alternative,value`, raw rating scale). The Yelp tables are stored
gzip-compressed (about 55 MB and 19 MB instead of 186 MB and 61 MB); the
loader reads both forms without extra code.

All four tables are rebuilt from the public sources by `data_prep/prepare.py`;
their sources and terms are listed in `data_prep/README.md`.

The loader (`mamm`) finds the datasets here by default; set `MAMM_DATA_ROOT` to
use another location.
