# Proposed changes in score function template

## Current score function signature

### Input to score function:
- The only input to the score function is the training data containing all the feature columns.
    - **training_data_frame :**  _(type: pandas.DataFrame)_ 

### Output from score function:
 - The output of the score function varies depending on the `problem_type`. 
    - For classification problems, the output should be a `tuple` of `(probabilities, predictions)`. Both `probabilities` and `predictions` are of type `numpy.ndarray`
    - For regression problems, the output should be a `numpy.ndarray` of `predictions`.
    - **predictions:** _(type: numpy.ndarray)_ 
        - The data type of this array should be same as dataset class label data type  e.g. `["A", "B", "C"... ]`
        - The shape of this array should be same as the length of the `training_data_frame`
    - **probabilities:** _(type: numpy.ndarray)_ 
        - Each element should be a probability vector with values between 0 and 1. e.g. `[[0.50,0.20,0.15,0.15] , [0.60,0.10,0.05,20.5], .......]`
        - The shape of this array should be the length of the `training_data_frame` x the number of unique classes in label column.


## Preface

1. The current score function has served us well for over 4 years, however, since we start supporting Drift metrics on newer input data types and problem types, the current signature is turning out to be inadequate.
2. **Prompt Template Assets:** Besides returning the prediction of a prompt, watsonx.ai also returns token probabilities, input and output token counts, reason why output was truncated etc.  The score function needs to return these additional fields, as Drift v2 currently computes change on the token counts too.
3. **Case of Image models:** For tabular and text models, the input training data can be a pandas dataframe. However, this will not work for image models due to the size of images etc. After looking at different notebooks at Kaggle, we have decided to accept the file path hosting the images as the input. This would facilitate reading images and doing necessary operations on them individually or in small batches.
4. **Existing functions/templates:** All existing functions for tabular data should continue to work as it is. This will be an additive change for now. Going forward, we can perhaps unify the two different signatures to one. 


## Proposed Change

### Input to score function:
- The only input to the score function is the training data containing all the feature columns.
    - **training_data_frame :**  _(type: pandas.DataFrame)_ : Kept for backward compatibility. 
    - **training_data :** _(type: Union[pandas.DataFrame, str])_ : Either a string pointing to the local file path for the images, or the pandas dataframe. In case of images, the sub-folders will act as the label for all the images contained within. e.g. User gives a folder path `/images` containing sub-directories `/images/cats` and `/images/dogs`. All the images inside `/images/cats` will have the label `cats` and so on.
        - Nested subdirectories are not allowed.
        - Images located directly under the path given e.g. `/images/abc.jpg` will not be read. Proper warning should be shown to the user.
    - **schema :** _(type: Dict[str, str])_ : This is for identifying different columns in the scoring response. 
        1. `prediction_column`: Name of the prediction column in the scoring response
        2. `probability_column`: Name of the probability column in the scoring response
        3. `input_token_count_column`: Name of the input token count column. Applicable when input data type is `unstructured_text` [prompt assets]
        4. `output_token_count_column`: Name of the output token count column. Applicable when input data type is `unstructured_text`. [prompt assets]
        5. `prediction_probability_column`: Name of the prediction probability column. Applicable when input data type is `unstructured_text` [prompt assets]
        5. `label_column`: Name of the label column. Applicable when input data type is `unstructured_image`. 

- One of `training_data_frame` or `training_data` should be present
- 

### Output from score function:
 - The output of the score function will be a `pandas.DataFrame` for all problem and input data types. The dataframe itself may or may not contain certain columns depending on the `problem_type`. 
    - For `binary` and `multiclass` problem types, the output dataframe should contain both `probability_column` and `prediction_column`.
    - For `regression` problems, the output dataframe should contain `prediction_column`.
    - For prompt asset related problem types, e.g. `classification`, `generation` etc., the output dataframe may contain the `input_token_count_column`, `output_token_count_column`, `prediction_probability_column` etc.
    - For `unstructured_image` input data types, output data frame will also contain the `label_column`. 

