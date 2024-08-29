
IBM watsonx.governance users are required to create a generative ai evaluator integrated system and provide the evaluator details for computing Answer Quality and Retrieval Quality metrics using LLM as judge for RAG task. This page provides the sample templates for creating the generative ai evaluator integrated systems.

## For IBM watsonx.governance in CPD 5.0.3 or WXG 2.0.3 and above

Below is the sample code to create various generative ai evaluators in CPD

### Supported evaluator types
- IBM watsonx.ai in local CPD
- IBM watsonx.ai in remote CPD
- IBM watsonx.ai in cloud
- Custom endpoint in CPD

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