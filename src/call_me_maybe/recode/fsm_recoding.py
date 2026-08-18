class state:
    """decoding states."""

    START = "START"
    NAME = "NAME"
    ARG_KEY = "ARG_KEY"
    ARG_VAL = "ARG_VAL"
    END = "END"

class fsm:
    def __init__(self, schema,functions, inv_vocabs): 
        self.result = {
            "name" :"",
            "prompt":"",
            "params" : {}
        }
        self.schemas = {},
        self.schema = schema,
        self.state = "start",
        self.functions = functions,
        self.inv_vocabs = inv_vocabs
    
    
    def get_valid_ids(self, so_far = ""):
        if self.state == state.NAME:
            return get_valid_tokens(so_far, self.functions ,self.inv_vocabs)
        
        elif self.state == state.ARG_KEY:
            rem = [k for k in self.schemas.keys() if k not in self.result["paranms"]]
            return self.get_valid_tokens(so_far, rem, self.inv_vocabs)
        
        elif self.state == state.ARG_VAL:
            arg_type = self.current_schema[self.current_arg]
            if arg_type in ("number","integer"):
                valid_tokens = []
                # stripped = so_far.replace("G", "")
                for tid, ts in self.inv_vocabs.items():
                    if ts.isdigit():
                        valid_tokens.append(tid)
                    elif ts == "." and so_far and "." not in so_far:
                        valid_tokens.append(tid)
                return valid_tokens
            elif arg_type == "string":
                valid_tokens = []
                for tid, ts in self.inv_vocabs.items():
                    if "Ċ" in ts:
                        continue
                    if not so_far: #lbdya dyal string so rah so_far katkon khawya flwl
                        cleaned = ts.replace("Ġ", "").strip()
                        if cleaned in ["", ",", "=", "'"]: #nhyd 3lya tokens dyal " ' " o trash symbols
                            continue
                        if cleaned in self.current_arg.lower().startswith(cleaned.lower()):
                            continue
                        cand = (so_far + cleaned).strip().lower()
                        if cand in self.result["prompt"].lower():
                            valid_tokens.append(tid)
                            
                            
                        
                        
                        

        