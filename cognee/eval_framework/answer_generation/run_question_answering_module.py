import asyncio
import json

from cognee.eval_framework.answer_generation.answer_generation_executor import (
    AnswerGeneratorExecutor,
    retriever_options,
)
from cognee.infrastructure.databases.relational.get_relational_engine import (
    get_relational_config,
    get_relational_engine,
)
from cognee.infrastructure.files.storage import get_file_storage
from cognee.modules.data.models.answers_base import AnswersBase
from cognee.modules.data.models.answers_data import Answers
from cognee.shared.logging_utils import get_logger

logger = get_logger()


async def create_and_insert_answers_table(questions_payload):
    relational_config = get_relational_config()
    relational_engine = get_relational_engine()

    if relational_engine.engine.dialect.name == "sqlite":
        await get_file_storage(relational_config.db_path).ensure_directory_exists()

    async with relational_engine.engine.begin() as connection:
        if len(AnswersBase.metadata.tables.keys()) > 0:
            await connection.run_sync(AnswersBase.metadata.create_all)

    async with relational_engine.get_async_session() as session:
        data_point = Answers(payload=questions_payload)
        session.add(data_point)
        await session.commit()


async def run_question_answering(
    params: dict, system_prompt="answer_simple_question_benchmark.txt", top_k: int | None = None
) -> list[dict]:
    if params.get("answering_questions"):
        logger.info("Question answering started...")
        def _load_questions():
            with open(params["questions_path"], "r", encoding="utf-8") as f:
                return json.load(f)

        try:
            questions = await asyncio.to_thread(_load_questions)
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find the file: {params['questions_path']}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Error decoding JSON from {params['questions_path']}: {e}")

        logger.info(f"Loaded {len(questions)} questions from {params['questions_path']}")

        if params["qa_engine"] == "beam_router":
            from cognee.eval_framework.answer_generation.beam_router import BEAMRouter

            router = BEAMRouter()
            answers = await router.answer_questions(questions)
        else:
            answer_generator = AnswerGeneratorExecutor()
            answers = await answer_generator.question_answering_non_parallel(
                questions=questions,
                retriever=retriever_options[params["qa_engine"]](
                    system_prompt_path=system_prompt, top_k=top_k
                ),
            )
        def _write_answers() -> None:
            with open(params["answers_path"], "w", encoding="utf-8") as f:
                json.dump(answers, f, ensure_ascii=False, indent=4)

        await asyncio.to_thread(_write_answers)

        await create_and_insert_answers_table(answers)
        logger.info("Question answering End...")

        return answers
    else:
        logger.info(
            "The question answering module was not executed as answering_questions is not enabled"
        )
        return []
