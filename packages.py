import ast

def get_imports(file_path):
    with open(file_path, 'r', encoding='latin-1') as file:  # Spécifier l'encodage utf-8
        tree = ast.parse(file.read(), filename=file_path)
    
    imports = []

    for node in ast.walk(tree):
        # Recherche les importations directes
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        
        # Recherche les importations via "from ... import ..."
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module)
    
    return set(imports)  # Retourner un ensemble pour éviter les doublons

