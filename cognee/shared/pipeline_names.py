"""Names of the pipelines cognify() runs.

A pipeline's name is what ``pipeline_runs.pipeline_name`` records for each run
and the key of the per-item completion stamp in ``Data.pipeline_status``
(``pipeline_status[pipeline_name][str(dataset_id)]``). Status readers select
runs by these names, so they live in one leaf module that imports nothing from
cognee.

``cognify()`` builds memory in two runs per dataset, in this order
(``cognee.modules.cognify.memory_pipelines``): indexing, then cognify.
"""

# add(): stages data; writes no graph datapoints.
ADD_PIPELINE_NAME = "add_pipeline"
# 1. Chunks the documents and stores + embeds the chunks: chunk search answers.
INDEXING_PIPELINE_NAME = "indexing_pipeline"
# 2. Entity/relationship extraction, summaries, the final write: graph search.
COGNIFY_PIPELINE_NAME = "cognify_pipeline"
# The name code repository builds ran under before SDK-793. They run under
# cognify_pipeline now; the status readers keep this name as a deprecated alias
# of it, and earlier runs recorded under it still count as graph builds.
CODE_GRAPH_PIPELINE_NAME = "code_graph_pipeline"
# Every pipeline in cognee/memify_pipelines (the improve stages among them) runs
# under this one name, whichever tasks it carries.
MEMIFY_PIPELINE_NAME = "memify_pipeline"
