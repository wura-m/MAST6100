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

# Looking at both the p-values and z-values we see that citric acid and total sulfur dioxide isn't significant in both medium vs low and high vs low.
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



# Decision Tree

#Fitting Classification Trees

#Installing packages
install.packages("rpart")
library(rpart)
library(rpart.plot)

#Building the tree using the train data
tree_model <- rpart(quality_category ~ . - quality, 
                    data = wine_train,
                    method = "class",
                    control = rpart.control(minsplit = 10, cp = 0.01))

#Visualisation of the tree
rpart.plot(tree_model, box.palette = "auto", nn = TRUE)

#Summary of the decision tree
summary(tree_model)

#Making predictions of the tree and evaluating
predictions <- predict(tree_model, wine_test, type = "class")

library(caret)
#Creating the confusion matrix
confusionMatrix(predictions, wine_test$quality_category)


# Pruning the Tree

printcp(tree_model) 

#Identifies the optimal cp value
optimal_cp <- tree_model$cptable[which.min(tree_model$cptable[, "xerror"]), "CP"]

#Prunes the tree
pruned_tree <- prune(tree_model, cp = optimal_cp)

#Visualises the pruned tree
rpart.plot(pruned_tree)

# Prediction of the pruned tree
pruned_predictions <- predict(pruned_tree, wine_test, type = "class")

library(caret)
#Confusion matrix of the pruned tree
confusionMatrix(pruned_predictions, wine_test$quality_category)
#Test accuracy is 58.19%


# Making predictions on the training data
pruned_train_predictions <- predict(pruned_tree, wine_train, type = "class")

# Calculating training accuracy
mean(pruned_train_predictions == wine_train$quality_category)
#Training accuracy is 56.96%

# The training and test data set are very similar, with the test accuracy being slightly better by 1.23%, indicating that the model
# performs similarly in both data sets.



# Random Forest

#Installing packages
install.packages("randomForest")
library(randomForest)

set.seed(1)

#Building random forest
rf_model <- randomForest(quality_category ~ . -quality,
                         data = wine_train,
                         mtry = 3, 
                         importance = TRUE)
rf_model
#OOB error rate is 29.38%

#Predictions on the test data
rf_predict <- predict(rf_model, newdata = wine_test)

#Calculating test accuracy
mean(rf_predict == wine_test$quality_category)
#Test accuracy = 72.47%

#Confusion Matrix
table(wine_test$quality_category, rf_predict)

#Variable importance
importance(rf_model)

#Visualising the variable importance
varImpPlot(rf_model)

# In the model we see that alcohol is the most important predictor according to 
# both MeanDecreaseAccuracy andMeanDecreaseGini, followed by  density and then volatile acidity


# Deep Learning

#Loading Required Packages
library(reticulate)
use_condaenv("r-reticulate", required = TRUE)

library(keras3)
library(magrittr)

# Defining the model
model <- keras_model_sequential() %>%
  layer_dense(units = 128, activation = 'relu', input_shape = c(11)) %>%
  layer_dropout(rate = 0.4) %>%
  layer_dense(units = 64, activation = 'relu') %>%
  layer_dropout(rate = 0.3) %>%
  layer_dense(units = 3, activation = 'softmax')

# Compiling the model
model %>% compile(
  loss = 'categorical_crossentropy',
  optimizer = optimizer_rmsprop(),
  metrics = c('accuracy')
)

# Training the model
x_train <- scale(wine_train[, 1:11])
x_test <- scale(wine_test [, 1:11],
                center = attr(x_train, "scaled:center"),
                scale = attr(x_train, "scaled:scale"))

y_train <- to_categorical(as.integer(wine_train$quality_category)-1, 3)
y_test <- to_categorical(as.integer(wine_test$quality_category) -1, 3)

# Fitting the model
wine_history <- model %>% fit(
  x_train, y_train,
  epochs = 30, batch_size = 128,
  validation_split = 0.2
)

#Plotting the model
plot(wine_history)


# Creating confusion matrix

library(caret)
dl_probabilities <- model %>% predict(x_test)
dl_predicted_class <- factor(c("Low", "Medium", "High")[max.col(dl_probabilities)],
                             levels = c("Low", "Medium", "High"))
confusionMatrix(data = dl_predicted_class,
                reference = wine_test$quality_category)

# We see that the accuracy of the model is 60.15%, indicating that it is the second best model in correctly predicting wine samples into their respective category.