"""Compatibility entry point; delegates to the corrected workflow."""
import sys
from workflow import main

if __name__ == '__main__':
    sys.argv.insert(1, 'forecast')
    main()
