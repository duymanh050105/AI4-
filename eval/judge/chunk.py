import sys; sys.path.insert(0, ".")
from agent import data
c = data.load_chunks()[sys.argv[1]]; print(c["breadcrumb"], "| tr.", c["page_print"]); print(c["text"])
