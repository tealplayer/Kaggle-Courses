import pandas as pd

#accidents = pd.DataFrame()

#roadway_features = ["Amenity", "Bump", "Crossing", "GiveWay",
    #"Junction", "NoExit", "Railway", "Roundabout", "Station", "Stop",
    #"TrafficCalming", "TrafficSignal"]

#accidents['RoadwayFeatures'] = accidents[roadway_features].sum(axis=1)

#accidents[["RoadwayFeatures"] + roadway_features].head(10)

# this gets the boolean values in the US Accidents dataset and it adds the number of 'True's for each index

df = pd.read_csv('/Users/srgtchuckles/Documents/melbourne_ml/melb_data.csv')

df[["Cardinal Direction", "Area"]] = (df['Regionname'].str.split(" ", expand=True))

print(df[["Regionname", "Cardinal Direction", "Area"]].head(10))

