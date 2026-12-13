#!/usr/bin/env python
"""이전 실행 방법 호환용. 실제 코드는 getitdone_agent/ 패키지에 있다.

    python reflectandagent.py          # == python -m getitdone_agent
"""

from getitdone_agent.__main__ import main

if __name__ == "__main__":
    main()
