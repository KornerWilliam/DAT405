import pandas
import numpy
import matplotlib.pyplot as plt

# Loading the csv files into DataFrames
gdp = pandas.read_csv("gdp_per_capita.csv")
life_expectancy = pandas.read_csv("life_expectancy.csv")

# Merge the two dataframes. Only the data from 2018, and merge based on Code, Entity, and Year
common = life_expectancy[life_expectancy['Year'] == 2018].merge(gdp, on=['Code', 'Entity', 'Year'])

# Drop unneccesary columns
common = common.drop(labels=["Year", "417485-annotations"], axis=1)

print(common)

# Creating graph
plot = common.plot.scatter(x = 'GDP per capita', y='Life expectancy', c='DarkBlue')
plt.show()