from api.index import app
from fastapi.staticfiles import StaticFiles
app.mount('/',StaticFiles(directory='public',html=True),name='frontend')
