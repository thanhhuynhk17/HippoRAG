generator target {
  output_type "python/pydantic"
  output_dir "../"
  version "0.226.1"
}

client<llm> OpenIEClient {
  provider openai-generic
  options {
    base_url "http://localhost:8000/v1"
    model "meta-llama/Llama-3.3-70B-Instruct"
  }
}

class NERResult {
  reasoning string @description("Analyze the paragraph and list the potential named entities before formatting them.")
  named_entities string[]
}

function ExtractEntities(passage: string) -> NERResult {
  client OpenIEClient
  prompt #"
    Your task is to extract named entities from the given paragraph.

    Paragraph:
    ---
    {{ passage }}
    ---

    {{ ctx.output_format }}
  "#
}

class Triple {
  subject string
  predicate string
  object string
}

class TripleResult {
  reasoning string @description("Analyze the relationships between the provided entities based on the paragraph.")
  triples Triple[]
}

function ExtractTriples(passage: string, named_entities: string[]) -> TripleResult {
  client OpenIEClient
  prompt #"
    Your task is to construct an RDF (Resource Description Framework) graph from the given passage and named entity lists.

    Requirements:
    - Each triple should contain at least one, but preferably two, of the named entities in the list.
    - Clearly resolve pronouns to their specific names.

    Paragraph:
    ---
    {{ passage }}
    ---

    Named Entities:
    ---
    {% for entity in named_entities %}
    - {{ entity }}
    {% endfor %}
    ---

    {{ ctx.output_format }}
  "#
}
