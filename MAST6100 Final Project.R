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



# GLM

# Creating 3 categories of quality
wine$quality_category <- ifelse(wine$quality <= 5, "Low",
                                ifelse(wine$quality == 6, "Medium", "High"))

# Converting the quality categories into a factor
wine$quality_category <- factor(wine$quality_category,
                                levels = c("Low", "Medium", "High"))


# Checking whether it worked
table(wine$quality_category)


# Storing variables
wine_x <- wine [, 1:11]
wine_y <- wine$quality_category


# Splitting data into training and test data

# Installing packages
install.packages("caret")
library(caret)

set.seed(12)

# Splitting into training set and testing set where the training set consists of 2/3 of borrowers and testing set 1/3 of the remaining borrowers

trainIndex <- createDataPartition(factor(wine$quality_category),
                                  p = 2/3,
                                  list = FALSE,
                                  times = 1)

wine_train <- wine[trainIndex, ]
wine_test <- wine[-trainIndex, ]

#Checking if it was split correctly
dim(wine_train)
dim(wine_test)


# Check the 3 category distribution in training and test sets
table(wine_train$quality_category)
table(wine_test$quality_category)


# Fitting multinomial logistic regression model using training set
library(nnet)

glm_model <- multinom( quality_category ~ fixed.acidity + volatile.acidity + citric.acid + residual.sugar + 
                         chlorides + free.sulfur.dioxide + total.sulfur.dioxide + density + pH + sulphates + 
                         alcohol, data = wine_train)

summary (glm_model)
# In the summary we see the relationships between the variables and the chance of them belonging to medium vs low and high vs low.
# In volatile acidity, total sulfur dioxide, chlorides and density we see that both coefficients are negative, indicating that having a higher volatile acidity, total sulfur dioxide, chlorides and density
# is associated with a wine being of low quality. 
# With the alcohol, sulphates, pH, free sulfur dioxide and residual sugar, we see that both the coefficients are positive, indicating that having a higher alcohol, sulphates, pH, free sulfur dioxide and residual sugar
# has a higher association of the wine belonging in the medium and high quality rather than low quality.


#Calculating the z-values
z_values <- summary(glm_model)$coefficients/ summary(glm_model)$standard.errors
z_values

#Calculating the p-values
p_values <- 2 * (1 - pnorm(abs(z_values)))
p_values

# Looking at both the p-values and z-values we see that citirc acid total sulfur dioxide isn't significant in both medium vs low and high vs low.
# Also see that pH isn't significant in the medium vs low but is significant for high vs low


#Prediction on the wine categories
head(predict(glm_model,
             newdata = wine_test,
             type = "class"))


# Obtaining predicted probabilities for each category
predicted_probabilities <- predict(glm_model,
                                   newdata = wine_test,
                                   type = "probs")
head(predicted_probabilities)

# Convert predicted probabilities into predicted classes
predicted_class <- colnames(predicted_probabilities)[
  max.col(predicted_probabilities)
]

# Create confusion matrix to compare actual and predicted categories
table(wine_test$quality_category, predicted_class)


# Checking accuracy on the test set
mean(wine_test$quality_category == predicted_class)
# The test accuracy here is 58.55%


# Checking accuracy on the training set
predicted_train <- predict(glm_model,
                           newdata = wine_train,
                           type = "class"
                           )
mean(wine_train$quality_category == predicted_train)
# The training accuracy here is 57.39%

# The results shows that the model has similar performance on both data sets.