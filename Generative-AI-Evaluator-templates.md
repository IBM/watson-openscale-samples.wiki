
IBM watsonx.governance users are required to create a generative ai evaluator integrated system and provide the evaluator details for computing Answer Quality and Retrieval Quality metrics using LLM as judge for RAG task. This page provides the sample templates for creating the generative ai evaluator integrated systems.


## Integrated system parameters
| Parameter | Description |
|:-|:-|
| `name` | Name for the evaluator. |
| `description` | Description for the evaluator. |
| `type` | The type of integrated system. Provide `generative_ai_evaluator`. |
| `parameters` | The evaluator configuration details like `evaluator_type`, `space_id`, `project_id` and `model_id`. |
| `credentials` | The user credentials |
| `connection` [Optional]| The scoring endpoint details when the evaluator is of type `custom`. |

### The evaluator configuration `parameters`
The parameters mentioned below are required based on the evaluator type and its location.
| Parameter | Description |
|:-|:-|
| `evaluator_type` | The evaluator type. Supported values `watsonx.ai`, `custom` and `openai`. |
| `model_id` [Optional]| The id of the model to be used as judge. Required when the evaluator_type is `watsonx.ai` or `openai`. |
| `project_id` [Optional]| The project id where the user has access to invoke scoring against the above specified model. Required when the evaluator_type is `watsonx.ai` and location of it is remote CPD or Cloud. Only one of project or space id is needed.|
| `space_id` [Optional]| The space id where the user has access to invoke scoring against the above specified model. Required when the evaluator_type is `watsonx.ai` and location of it is remote CPD or Cloud. Only one of project or space id is needed.|

### Supported `model_id`s for each evaluator type
| Evaluator Type | Supported Model IDs | Additional Info |
|:-|:-|:-|
| `watsonx.ai` | google/flan-t5-xl, google/flan-t5-xxl, google/flan-ul2, mistralai/mixtral-8x7b-instruct-v01, ibm/granite-3-8b-instruct, mistralai/mistral-large, ibm/granite-3-3-8b-instruct, meta-llama/llama-3-3-70b-instruct, meta-llama/llama-4-maverick-17b-128e-instruct-fp8, openai/gpt-oss-120b, ibm/granite-3-2-8b-instruct |  |
| `openai` | Any avaialble OpenAI model can be configured | **Note**: Use a model with a sufficiently high TPM limit. We recommend models that support more than 200,000 tokens. Models with lower token limits can become a bottleneck in our process. |

### `Credentials` parameters
The parameters mentioned below are required based on the evaluator type and its location.
| Parameter | Description |
|:-|:-|
| `wml_location` [Optional]| The location of watsonx.ai. Required when the evaluator type is `watsonx.ai`.Supported values are `cpd_local`, `cpd_remote`, `cloud_remote`. |
| `username` [Optional]| Specify the username for accessing evaluators in CPD. Not required for WML evaluators in local CPD. |
| `uid` [Optional]| The uid of the user. Required when the wml_location is `cpd_local` |
| `apikey` [Optional]| The user API key. Not required when the wml_location is `cpd_local`.<br> For the `openai` evaluator type, an OpenAI specific API key must be provided. |
| `url` [Optional]| The watsonx.ai host url. Required when the wml_location is `cpd_remote` or `cloud_remote`. |
| `auth_provider` [Optional]| The type of authentication provider. Required only for custom evaluators. Supported values are `cloud` or `cpd`. |
| `auth_url` [Optional]| The authentication url. Required when incase of custom evaluators on CPD. |
| `auth_type` [Optional]| The type of authentication mechanism. Required only for custom evaluators. Supported value is `api_key`. |


## Evaluator for IBM watsonx.governance in cloud

Below is the sample code to create various generative ai evaluators in IBM cloud

### Supported evaluator types
- IBM watsonx.ai in cloud
- Custom endpoint in cloud
- OpenAI hosted model

#### IBM watsonx.ai in cloud

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator

CLOUD_API_KEY = "<YOUR_APIKEY>"
SERVICE_URL = "https://aiopenscale.cloud.ibm.com"
IAM_URL="https://iam.cloud.ibm.com"

authenticator = IAMAuthenticator(apikey=CLOUD_API_KEY, url=IAM_URL)
gov_client = APIClient(authenticator=authenticator, service_url=SERVICE_URL)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "watsonx.ai",
        "model_id": ModelTypes.FLAN_UL2,
    },
    credentials={
        "wml_location": "cloud",
        "apikey": CLOUD_API_KEY,
        "url": "https://us-south.ml.cloud.ibm.com",
        "auth_url": IAM_URL
    }
)
```

#### Custom endpoint in cloud

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator

CLOUD_API_KEY = "<YOUR_APIKEY>"
SERVICE_URL = "https://aiopenscale.cloud.ibm.com"
IAM_URL="https://iam.cloud.ibm.com"

authenticator = IAMAuthenticator(apikey=CLOUD_API_KEY, url=IAM_URL)
gov_client = APIClient(authenticator=authenticator, service_url=SERVICE_URL)
gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "custom",
    },
    credentials={
        "apikey": CLOUD_API_KEY,
        "auth_provider": "cloud",
        "auth_url": IAM_URL,
        "auth_type": "api_key"
    },
    connection={
        "endpoint": "<https://scoring_url>"
    }
)
```

#### OpenAI hosted model

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator

CLOUD_API_KEY = "<YOUR_APIKEY>"
SERVICE_URL = "https://aiopenscale.cloud.ibm.com"
IAM_URL="https://iam.cloud.ibm.com"

authenticator = IAMAuthenticator(apikey=CLOUD_API_KEY, url=IAM_URL)
gov_client = APIClient(authenticator=authenticator, service_url=SERVICE_URL)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "openai",
        "model_id": "gpt-4o-mini",
    },
    credentials={
        "apikey": "<YOUR OPENAI API KEY>",
        "url": "https://api.openai.com/v1"
    }
)
```

## Evaluator for IBM watsonx.governance in OnPrem CPD 5.0.3 or WXG 2.0.3 and above

Below is the sample code to create various generative ai evaluators in CPD

### Supported evaluator types
- IBM watsonx.ai in local CPD
- IBM watsonx.ai in remote CPD
- IBM watsonx.ai in cloud
- Custom endpoint in CPD
- OpenAI hosted model

#### IBM watsonx.ai in local CPD

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import CloudPakForDataAuthenticator

CPD_CREDENTIALS = {
     "url": "<CPD_URL>",
     "username": "<YOUR_USERNAME>",
     "apikey": "<YOUR_APIKEY>"
}

authenticator = CloudPakForDataAuthenticator(
        url=CPD_CREDENTIALS["url"],
        username=CPD_CREDENTIALS["username"],
        password=CPD_CREDENTIALS["apikey"],
        disable_ssl_verification=True
    )
gov_client = APIClient(service_url=CPD_CREDENTIALS["url"], authenticator=authenticator)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "watsonx.ai",
        "model_id": ModelTypes.FLAN_UL2,
    },
    credentials={
        "wml_location": "cpd_local",
        "uid": "<USER_ID>",
        "url": CPD_CREDENTIALS["url"],
    }
)
```

#### IBM watsonx.ai in remote CPD

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import CloudPakForDataAuthenticator

CPD_CREDENTIALS = {
     "url": "<CPD_URL>",
     "username": "<YOUR_USERNAME>",
     "apikey": "<YOUR_APIKEY>"
}

authenticator = CloudPakForDataAuthenticator(
        url=CPD_CREDENTIALS["url"],
        username=CPD_CREDENTIALS["username"],
        apikey=CPD_CREDENTIALS["apikey"],
        disable_ssl_verification=True
    )
gov_client = APIClient(service_url=CPD_CREDENTIALS["url"], authenticator=authenticator)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "watsonx.ai",
        "model_id": ModelTypes.FLAN_UL2,
        "project_id": "<REMOTE_CPD_PROJECT_ID>",
        "space_id": "<REMOTE_CPD_SPACE_ID>"
        # Only one of space or project id is required
    },
    credentials={
        "wml_location": "cpd_remote",
        "username": "<REMOTE_CPD_USERNAME>",
        "apikey": "<REMOTE_CPD_API_KEY>",
        "url": "<REMOTE_CPD_HOST_URL>",
    }
)
```
#### IBM watsonx.ai in Cloud

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import CloudPakForDataAuthenticator

CPD_CREDENTIALS = {
     "url": "<CPD_URL>",
     "username": "<YOUR_USERNAME>",
     "apikey": "<YOUR_APIKEY>"
}

authenticator = CloudPakForDataAuthenticator(
        url=CPD_CREDENTIALS["url"],
        username=CPD_CREDENTIALS["username"],
        apikey=CPD_CREDENTIALS["apikey"],
        disable_ssl_verification=True
    )
gov_client = APIClient(service_url=CPD_CREDENTIALS["url"], authenticator=authenticator)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "watsonx.ai",
        "model_id": ModelTypes.FLAN_UL2,
        "project_id": "<CLOUD_PROJECT_ID>",
        "space_id": "<CLOUD_SPACE_ID>"
        # Only one of space or project id is required
    },
    credentials={
        "wml_location": "cloud_remote",
        "apikey": "<CLOUD_API_KEY>",
        "url": "https://us-south.ml.cloud.ibm.com"
    }
)
```

#### Custom endpoint in CPD

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import CloudPakForDataAuthenticator

CPD_CREDENTIALS = {
     "url": "<CPD_URL>",
     "username": "<YOUR_USERNAME>",
     "apikey": "<YOUR_APIKEY>"
}

authenticator = CloudPakForDataAuthenticator(
        url=CPD_CREDENTIALS["url"],
        username=CPD_CREDENTIALS["username"],
        apikey=CPD_CREDENTIALS["apikey"],
        disable_ssl_verification=True
    )
gov_client = APIClient(service_url=CPD_CREDENTIALS["url"], authenticator=authenticator)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "custom",
    },
    credentials={
        "username": "<YOUR_USERNAME>",
        "apikey": "<API_KEY>",
        "auth_provider": "cpd",
        "auth_url": "<CPD_HOST_URL>",
        "auth_type": "api_key",
    },
    connection={
        "endpoint": "<https://scoring_url>"
    }
)
```

#### OpenAI hosted model

```python
from ibm_watson_openscale import APIClient
from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes
from ibm_cloud_sdk_core.authenticators import CloudPakForDataAuthenticator

CPD_CREDENTIALS = {
     "url": "<CPD_URL>",
     "username": "<YOUR_USERNAME>",
     "apikey": "<YOUR_APIKEY>"
}

authenticator = CloudPakForDataAuthenticator(
        url=CPD_CREDENTIALS["url"],
        username=CPD_CREDENTIALS["username"],
        apikey=CPD_CREDENTIALS["apikey"],
        disable_ssl_verification=True
    )
gov_client = APIClient(service_url=CPD_CREDENTIALS["url"], authenticator=authenticator)

gen_ai_evaluator = gov_client.integrated_systems.add(
    name="<YOUR METRIC EVALUATOR NAME>",
    description="<YOUR METRIC EVALUATOR DESC>",
    type="generative_ai_evaluator",
    parameters={
        "evaluator_type": "openai",
        "model_id": "gpt-4o-mini",
    },
    credentials={
        "apikey": "<YOUR OPENAI API KEY>",
        "url": "https://api.openai.com/v1"
    }
)
```