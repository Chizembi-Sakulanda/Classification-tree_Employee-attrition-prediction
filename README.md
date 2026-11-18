# Employee Attrition Classification Predictive Model
# Introduction

This classification predictive model presented in this repository is an altered version of an example I conducted during a data science short course. This example seeks to use a decision tree to aid a fictional HR department in predicting the likelihood of a current (or future) employee staying with the company or leaving (either voluntarily or by termination).
The basis of this investigation centres on the question: Will this employee leave or stay? A yes answer represents employee departure, and no represents employee retention.
The data for this example was extracted from [Kaggle]([url](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)). The web page does not specify any licence and, as such, it should be expressly emphasised that this work does not seek to claim any ownership over the extracted data. Its use is solely for academic purposes, and no commercial gain has been derived from its use. 

# Discussion
## Pre-Treatment
The data used for this investigation has 1470 listed observations and 35 columns. An initial review of the features determined that EmployeeNumber, EmployeeCount, Over18 and StandardHours did not appear to be informative variables that could influence model performance, so they were removed. This left 30 features and one target variable. 7 categorical features were identified and required one-hot encoding. These features were BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, and OverTime. No duplicates or missing values were identified. Encoding these variables produces 28 columns, resulting in the model having 51 predictor columns. 

The data used for the model was split into training and testing data using the conventional 75-25 ratio. 

## Tree Development
The DecisionTreeClassifier imported from sklearn.tree was used in this example.

# Results Analysis
## Notebook 1.0
After being split into training and test samples, the number of observations in each group was 1102 and 368, respectively.  With 1233 of the 1470 observations, the baseline prediction score should be 83.90%. The initial accuracy score of the tree is reported at 79.08%. The tree reported a depth of 17 levels and 131 leaves. A plot comparing training and test set accuracy showed that the model was severely overfitted, with a lower number of minimum samples per leaf.

Five-fold cross-validation was employed to identify the optimal minimum number of observations permitted on each leaf node.  The optimal number was found to be 23. Using this optimal number increased the accuracy score of the tree to 84.78%. The initial split on the optimal tree was made on TotalWorkingYears <= 1.5. The majority of this sample (73 samples) who had less than that number of years of work experience did not leave the company. But of this group, those who were less than 26 years old were more likely to leave the company. Among  the employees who had more than 1.5 years work experience (1029), evidence of overtime is the next strongest predictor in separating the samples. The first class that is recorded as terminated from the right-hand side of the tree is on the 5th level. 

The final model had a depth of 10 levels and 39 leaves. The confusion matrix revealed a false positive rate of 5.48% and a false negative rate of 67.24%. This suggested that the model severely under-predicts the departure of employees. 

## Notebook 2.0
The second notebook was created to explore additional elements that can both affect the model’s accuracy and provide insight into the model’s performance beyond an accuracy score. 

The first additional element is introducing stratification to the data. One of the limitations of splitting the data into training and testing batches is that the function train_test_split does not inherently provide a proportional separation of the two classes within the dataset; in this case, that is employees who left and those who stayed. The consequence of this is that the training and test batches are skewed heavily in favour of the stayed observations, as there are ultimately more stayed observations. Introducing stratification ensures that the ratio of “Stayed” and “Departed” observations is kept proportional within the training and test batches. Following stratification, the initial tree accuracy score is 78.53%. Following optimisation, the test accuracy increased to 84.51%. 

Additional metrics introduced to evaluate the effectiveness of the model were the precision score, the recall score and the F1 score. The first measures how trustworthy the positive predictions are. Of all the items labelled positive, it measures how many actually are predicted to be – the true positive rate. The second measures how many true positive predictions are made. It measures the proportion of employees who actually left against those predicted to leave – the false positive rate. The F1 score combines recall and precision using the harmonic mean. This is an attempt to find a trade-off between the two. 

|  | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- |
| Stayed | 0.87 | 0.96 | 0.91 |
| Departed | 0.54 | 0.25 | 0.34 |

Another treatment introduced to the data was the addition of weight balancing. Under standard procedure, Scikit-learn calculates weights for each observation equally. But with most observations belonging to the “Stay” group, a tree can achieve a better accuracy score by creating splits that favour the majority class. By introducing the class_weight function, the model now calculates weights inversely proportional to frequency. For the stratified datasets, an observation belonging to the “Departed” class has 5.2x the weight of an observation from “Stay”. Before weight balancing, the model predicted 15 out of 59 departures. After, the model predicted 39 out of 59 departures. This means that the unbalanced model missed three-quarters of the people who left, but the balanced model only missed one-third of those who left.

The impact of weight balancing on the additional metrics is as follows

|  | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- |
| Stayed | 0.92 | 0.72 | 0.81 |
| Departed | 0.31 | 0.66 | 0.43 |

The effect is that the model’s recall for when an employee leaves is much better, but its precision in predicting when an employee leaves is lower. An inverse effect is also seen when predicting “Stay”. The model improves its precision on employees who stayed, but reduces its recall for the class. 

The final tree accuracy for the class-balanced dataset is 71.47%. That represents approximately a 13-percentage-point drop in accuracy compared to the unbalanced tree. The confusion matrix of the balanced tree, with stratified data, recorded a false positive rate of 27.51% and a false negative rate of 33.90%. 

Beyond functioning as a metric which seeks to balance precision and recall, the F1 score actually helped tune the hyperparameter of the optimal minimum samples per leaf. After the initial use of cross-validation with no class weighting, the optimum value was determined to be 28. However, after introducing class weighting and defining the F1 score on those who left, the best mean score of 0.408 was produced with a minimum of 12 samples per leaf. This ultimately produced a fitted tree with an accuracy of 70.92%, a depth of 14 layers and 65 leaves. 

# Conclusion

The initial notebook presents a final model that, while producing the highest accuracy score of 84.78%, severely under-predicts the number of employees who leave, as it has a false positive rate of 67.24%. However, this notebook has elements that are undesirable. Namely, the use of unstratified data and the final model accuracy only being slightly higher than the baseline prediction; the lack of additional analysis metrics limits the scope of analysis. 

The stratified model presented a lower training and test accuracy score. The addition of measuring recall, precision and the F1 score allowed for a more nuanced view of the model’s performance. The data was also then balanced to account for the disproportionate size of the Stayed and Departed classes. The weight-adjusted data improved the model’s recall when predicting workers who had left, but decreased it for predicting those who stayed. The inverse was true for the precision score. 

So which model is better? Ultimately, the answer here is subjective to the user’s needs. Should an HR department believe that the cost of incorrectly flagging a potential departure is lower than the cost of an employee actually leaving, then choosing the model with a higher recall rate is preferable. In this case, that would be the balanced model. If the company wishes to be conservative in predicting who leaves, the stratified model with no weight-balancing would be the preferred choice.  If overall accuracy is the main goal, then selecting the stratified, unbalanced model would be the preferred choice.  

# Bibliography
Muhammet. (2023, August 3). https://medium.com/@bayrakm/slice-and-dice-your-dataset-an-introduction-to-data-stratification-8ead309c498f. Retrieved from Medium: https://medium.com/@bayrakm/slice-and-dice-your-dataset-an-introduction-to-data-stratification-8ead309c498f

Kaggle. (n.d.). IBM HR Analytics Employee Attrition & Performance . Retrieved from Kaggle: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

Kashyap, P. (2024, December 2). Understanding Precision, Recall, and F1 Score Metrics. Retrieved from Medium: https://medium.com/@piyushkashyap045/understanding-precision-recall-and-f1-score-metrics-ea219b908093

