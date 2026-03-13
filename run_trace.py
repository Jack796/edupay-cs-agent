import traceback
import test_query

try:
    test_query.main()
except Exception as e:
    with open("err.txt", "w") as f:
        f.write(traceback.format_exc())
