# Wine Quality Classification



# Import the white wine data set correctly
wine <- read.csv(
  "winequality-white.csv",
  sep = ";",
  header = TRUE
)

# Display the first 6 rows
head(wine)

# Check the number of rows and columns
dim(wine)

# Check the column names
names(wine)

# Provides dimension
dim(wine)


# 1. Check the structure of the dataset
str(wine)

# 2. Check summary statistics
summary(wine)

# 3. Check for missing values
colSums(is.na(wine))

# 4. Check the different wine quality scores
table(wine$quality)

# 5. Check the number of duplicated rows
sum(duplicated(wine))



# EDA of the data

# Selecting the 11 physicochemical variables
wine_predictors <- wine[, 1:11]

# Standardising the variables
wine_scaled <- scale(wine_predictors)

# Creating boxplot
boxplot(wine_scaled,
        main = "Boxplot of Standardised Phsicochemical Variables",
        ylab = "Standardised Values",
        las = 2,
        col = "lightblue")


#Creating histograms of the variables

par(mfrow = c(4,3))

for ( i in 1:11){
  hist(wine_predictors[, i],
       main = names(wine_predictors) [i],
       xlab = "Values",
       col = "lightblue",
       border = "white")
}
par(mfrow = c(1,1))
