# Data preparation

`prepare.py` turns the public raw files of the four benchmarks into the two
tables the code reads:

    <out>/<Dataset>/edges.csv             source,target           one directed trust arc per row
    <out>/<Dataset>/preferences_full.csv  node,alternative,value  one expressed rating per row (raw scale)

plus two mapping files (`nodes.csv`, `alternatives_full.csv`) that keep the
source identifiers and attributes.

All four datasets are already included under `data/`, so the commands below are
only needed to rebuild them (Yelp takes about 2.5 minutes):

    python prepare.py FilmTrust --src <dir with ratings.txt and trust.txt> --out ../data
    python prepare.py LastFM   --src <hetrec2011-lastfm-2k> --out ../data
    python prepare.py Ciao     --src <dir with rating.mat and trustnetwork.mat> --out ../data
    python prepare.py Yelp     --src <yelp_dataset> --out ../data

## Protocol

The four datasets follow one protocol:

1. **One rating per (user, item).** The latest evaluation wins where
   timestamps exist (Yelp); otherwise duplicates are averaged (FilmTrust,
   Ciao); LastFM has no duplicates. Ratings with a value below 1 are dropped
   (34 rows in Ciao).
2. **Node set**: the users with at least one retained rating.
3. **Social graph** from the native relations only, never from behaviour: a
   directed trust link stays a single arc (FilmTrust, Ciao); a mutual
   friendship is stored as two arcs (LastFM, Yelp); self-loops are dropped.
4. **Largest strongly connected component** of the trust graph, so that every
   DM is both a source and a recipient of influence (on a symmetric friendship
   graph this is the largest connected component).
5. **Numbering**: nodes by breadth-first search from the smallest source id
   (neighbours in ascending source-id order); alternatives by descending
   frequency, source id ascending as the tie-break.
6. **Raw values** are stored; the normalization to `[0, 1]` happens when a
   dataset is loaded: `(r - 1) / 4` for Yelp and Ciao, `(r - 0.5) / 3.5` for
   FilmTrust, and `log1p` followed by min-max for the LastFM play counts.

## Sources

| Dataset | Reference | Files used |
|---|---|---|
| FilmTrust | G. Guo, J. Zhang, N. Yorke-Smith. A novel Bayesian similarity measure for recommender systems. IJCAI 2013 (the dataset is distributed on the first author's homepage) | `ratings.txt`, `trust.txt` |
| LastFM | I. Cantador, P. Brusilovsky, T. Kuflik. Second workshop on information heterogeneity and fusion in recommender systems (HetRec 2011) | `user_artists.dat`, `user_friends.dat`, `artists.dat` |
| Ciao | J. Tang, H. Gao, H. Liu. mTrust: discerning multi-faceted trust in a connected world. WSDM 2012 (product review dataset `ciao.zip`) | `rating.mat`, `trustnetwork.mat` |
| Yelp | Yelp Open Dataset (https://www.yelp.com/dataset) | `yelp_academic_dataset_user.json`, `..._review.json`, `..._business.json` |

Use the Ciao archive without review timestamps (`ciao.zip`: `rating.mat` with
284,086 rows and `trustnetwork.mat` with 111,781 rows); with the
timestamped trust file the strongly connected component shrinks from 6,535 to
2,158 users.

## Expected result

| Dataset | nodes | arcs | alternatives | ratings | runtime |
|---|---|---|---|---|---|
| FilmTrust | 244 | 1,038 | 1,511 | 7,514 | seconds |
| LastFM | 1,843 | 25,336 | 17,238 | 90,434 | seconds |
| Ciao | 6,535 | 109,766 | 102,730 | 269,681 | seconds |
| Yelp | 892,152 | 14,596,984 | 149,680 | 4,394,156 | about 2.5 minutes and 10 GB of RAM |

Yelp needs the JSON files (about 7 GB on disk). All four datasets are included
under `data/` (the Yelp tables gzip-compressed); each remains subject to the
terms of its source, so consult the terms before redistributing the data.
