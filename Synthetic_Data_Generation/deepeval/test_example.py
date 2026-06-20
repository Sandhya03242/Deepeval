from datasets import load_dataset
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GPTModel
from deepeval import assert_test
import pytest
from deepeval import evaluate

from dotenv import load_dotenv
load_dotenv()

dataset=load_dataset("json",data_files="C:\Deepeval\Synthetic_Data_Generation\deepeval\harry_potter_qa_dataset.json",split="train")
dataset=dataset.remove_columns(['id', 'source'])

data=[Golden(input=data['question'],actual_output=data['answer']) for data in dataset]
dataset=EvaluationDataset(goldens=data)


for data in dataset.goldens:
    dataset.add_test_case(
        LLMTestCase(input=data.input,
        actual_output=data.actual_output)
    )



model=GPTModel(model="gpt-5-nano",timeout=300)


answer_relevancy_metric=AnswerRelevancyMetric(model=model,verbose_mode=True)



@pytest.mark.parametrize("test_case",dataset.test_cases)
def test_data(test_case:LLMTestCase):
    assert_test(test_case,[answer_relevancy_metric])

