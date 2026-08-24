generator target {
  output_type "python/pydantic"
  output_dir "../"
  // Both sync and async clients are always generated; this only controls
  // what `from baml_client import b` resolves to. openie_baml.py always
  // awaits calls, so keep this in sync with that expectation.
  default_client_mode "async"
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
  named_entities string[] @description("Surface forms exactly as they appear in the paragraph. No paraphrasing, categorizing, or deduplicating across distinct mentions.")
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

test SampleCorpusEntities {
  functions [ExtractEntities]
  args {
    passage #"
      Introduction
      Thomas Christian Sudhof (German pronunciation: ['to:mas 'zy:t,ho:f] i; born December 22, 1955), ForMemRS, is a German-American biochemist known for his study of synaptic transmission. Currently, he is a professor in the school of medicine in the department of molecular and cellular physiology, and by courtesy in neurology, and in psychiatry and behavioral sciences at Stanford University.
    "#
  }
}

class Triple {
  subject string @description("Should match one of the provided named entities where possible, resolved to its full form (no bare pronouns).")
  predicate string @description("A short, normalized relation phrase, e.g. 'is a', 'works at', 'born on'.")
  object string @description("The value or entity the predicate relates the subject to, resolved to its full form (no bare pronouns).")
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

test SampleCorpusTriples {
  functions [ExtractTriples]
  args {
    passage #"
      Introduction
      Thomas Christian Sudhof (German pronunciation: ['to:mas 'zy:t,ho:f] i; born December 22, 1955), ForMemRS, is a German-American biochemist known for his study of synaptic transmission. Currently, he is a professor in the school of medicine in the department of molecular and cellular physiology, and by courtesy in neurology, and in psychiatry and behavioral sciences at Stanford University.
    "#
    named_entities [
      "Thomas Christian Sudhof",
      "December 22, 1955",
      "Stanford University"
    ]
  }
}
