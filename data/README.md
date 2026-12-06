# Data

## West Bengal subset (included)

`wb_station_day_merged.csv` has 3,165 daily station records for West Bengal, from
the Kaggle data set "Air Quality Data in India (2015 to 2020)" by Rohan Rao, which
is compiled from the Central Pollution Control Board (CPCB) monitoring network.
It is `station_day.csv` joined with `stations.csv` on `StationId`, keeping rows
whose State contains "Bengal". Nothing else was changed.

In this data set West Bengal means Kolkata only: seven WBPCB stations, from 10 April
2018 to 1 July 2020. Howrah, Asansol, Durgapur and Siliguri are not in it.

Please check the data set's licence on its Kaggle page before reusing the file, and
credit CPCB and the Kaggle author.

## Full Kaggle files (optional)

Download `station_day.csv` and `stations.csv` from Kaggle, put both in `data/`, and
the script joins them itself. Hourly files (`station_hour.csv`) work too: set
`DATA_PATH` at the top of `src/wb_aqi_geometry_project.py`.

## UCI Air Quality (not included)

`src/correlation_geometry_project.py` downloads `AirQualityUCI.csv` from the UCI
Machine Learning Repository the first time it runs. Put your own copy in `data/` to
skip the download. The file is not redistributed here.
