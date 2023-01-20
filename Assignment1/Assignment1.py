import pandas
import matplotlib.pyplot as plt

# Loading the csv files into DataFrames
gdp = pandas.read_csv("gdp_per_capita.csv")
life_expectancy = pandas.read_csv("life_expectancy.csv")

# Merge the two dataframes. Only the data from 2018, and merge based on Code, Entity, and Year
common = life_expectancy[life_expectancy['Year'] == 2018].merge(gdp, on=['Code', 'Entity', 'Year'])

# Drop unneccesary columns
common = common.drop(labels=["Year", "417485-annotations"], axis=1)
plt.show()

# Creating graph
plot = common.plot.scatter(x = 'GDP per capita', y='Life expectancy', c='DarkBlue')

#Qb)
mean_lifeexpect = common['Life expectancy'].mean() #72.63192771084339
std_dev = common['Life expectancy'].std() #7.772032526613781
morethanonestd = common[common['Life expectancy'] > mean_lifeexpect+std_dev]

#Qc)
mean_lifeexpect = common['Life expectancy'].mean() #72.63192771084339
std_dev_life = common['Life expectancy'].std() #7.772032526613781
mean_gdp = common['GDP per capita'].mean() #19030.64579457831
std_dev_gdp = common['GDP per capita'].std() #20286.783468991805
high_life = common[common['Life expectancy'] > mean_lifeexpect]
high_life_low_gdp = high_life[high_life['GDP per capita'] < mean_gdp]

#Qd)
mean_lifeexpect = common['Life expectancy'].mean() #72.63192771084339
std_dev_life = common['Life expectancy'].std() #7.772032526613781
mean_gdp = common['GDP per capita'].mean() #19030.64579457831
std_dev_gdp = common['GDP per capita'].std() #20286.783468991805
high_gdp = common[common['GDP per capita'] > mean_gdp]
high_gdp_low_life = high_gdp[high_gdp['Life expectancy'] < mean_lifeexpect]