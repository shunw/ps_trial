# code rules
- use uv to manage the virtual environment. use uv run xxxx.py for scripts, or use uv run -m src.xx for modules
- write the independent process like function or class, or even some dependent py file which can be imported as a package for useage. 

# folder rules
- put source code in the folder of src, and put the test code in the tests folder
- all the resource images are in the lib folder

# purpose
- need to find all people in one photo and cut out them and save as png files separately. For instance, if there are three people in the photo, there should be additional three png files, and each one png file with one people. 
- if there is no people in that picture, just print out the information in the terminal
- create test scripts in tests folder to verify. 
