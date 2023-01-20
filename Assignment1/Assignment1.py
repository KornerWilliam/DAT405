import pandas
import matplotlib.pyplot as plt

# Loading the csv files into DataFrames
gdp = pandas.read_csv("gdp_per_capita.csv")
life_expectancy = pandas.read_csv("life_expectancy.csv")

# Merge the two dataframes. Only the data from 2018, and merge based on Code, Entity, and Year
df = life_expectancy[life_expectancy['Year'] == 2018].merge(gdp, on=['Code', 'Entity', 'Year'])

# Drop unneccesary columns
df = df.drop(labels=["Year", "417485-annotations"], axis=1)
plt.show()

# Creating graph
plot = df.plot.scatter(x = 'GDP per capita', y='Life expectancy', c='DarkBlue')

#Qb)
mean_lifeexpect = df['Life expectancy'].mean() #72.63192771084339
std_dev = df['Life expectancy'].std() #7.772032526613781
morethanonestd = df[df['Life expectancy'] > mean_lifeexpect+std_dev]

#Qc)
mean_lifeexpect = df['Life expectancy'].mean() #72.63192771084339
std_dev_life = df['Life expectancy'].std() #7.772032526613781
mean_gdp = df['GDP per capita'].mean() #19030.64579457831
std_dev_gdp = df['GDP per capita'].std() #20286.783468991805
high_life = df[df['Life expectancy'] > mean_lifeexpect]
high_life_low_gdp = high_life[high_life['GDP per capita'] < mean_gdp]

#Qd)
mean_lifeexpect = df['Life expectancy'].mean() #72.63192771084339
std_dev_life = df['Life expectancy'].std() #7.772032526613781
mean_gdp = df['GDP per capita'].mean() #19030.64579457831
std_dev_gdp = df['GDP per capita'].std() #20286.783468991805
high_gdp = df[df['GDP per capita'] > mean_gdp]
high_gdp_low_life = high_gdp[high_gdp['Life expectancy'] < mean_lifeexpect]