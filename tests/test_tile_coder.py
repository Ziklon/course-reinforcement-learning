import pytest
import numpy as np
from src.tile_coder import TileCoder

@pytest.fixture
def tile_coder_2d():
    """Crea un TileCoder 2D para las pruebas usando un entero para tiles_per_dim."""
    num_tilings = 4
    tiles_per_dim = 5
    state_bounds = [[-1.0, 1.0], [-5.0, 5.0]]
    return TileCoder(num_tilings, tiles_per_dim, state_bounds)

def test_initialization(tile_coder_2d):
    """Prueba que el TileCoder se inicializa correctamente con un entero."""
    assert tile_coder_2d.num_tilings == 4
    assert np.array_equal(tile_coder_2d.tiles_per_dim, [5, 5])
    assert np.array_equal(tile_coder_2d.state_bounds, [[-1.0, 1.0], [-5.0, 5.0]])
    assert tile_coder_2d.total_tiles == 4 * (5 * 5)

def test_initialization_with_list():
    """Prueba que el TileCoder se inicializa correctamente con una lista."""
    num_tilings = 4
    tiles_per_dim = [2, 3]
    state_bounds = [[-1.0, 1.0], [-5.0, 5.0]]
    coder = TileCoder(num_tilings, tiles_per_dim, state_bounds)
    
    assert coder.num_tilings == 4
    assert np.array_equal(coder.tiles_per_dim, [2, 3])
    assert coder.total_tiles == 4 * (2 * 3)

def test_get_active_tiles_returns_correct_number_of_tiles(tile_coder_2d):
    """Prueba que get_active_tiles devuelve el número correcto de teselas activas."""
    state = [0.0, 0.0]
    active_tiles = tile_coder_2d.get_active_tiles(state)
    assert len(active_tiles) == tile_coder_2d.num_tilings
    # Verificar que no haya duplicados
    assert len(set(active_tiles)) == tile_coder_2d.num_tilings

def test_get_active_tiles_state_within_bounds(tile_coder_2d):
    """Prueba get_active_tiles con un estado dentro de los límites."""
    state = [0.1, -2.5]
    active_tiles = tile_coder_2d.get_active_tiles(state)
    assert isinstance(active_tiles, list)
    assert all(isinstance(t, int) for t in active_tiles)
    # Los índices deben estar dentro del rango total de teselas
    assert all(0 <= t < tile_coder_2d.total_tiles for t in active_tiles)

def test_get_active_tiles_state_on_bounds(tile_coder_2d):
    """Prueba get_active_tiles con un estado justo en los límites."""
    state_lower = [-1.0, -5.0]
    state_upper = [1.0, 5.0]
    
    active_tiles_lower = tile_coder_2d.get_active_tiles(state_lower)
    active_tiles_upper = tile_coder_2d.get_active_tiles(state_upper)
    
    assert len(active_tiles_lower) == tile_coder_2d.num_tilings
    assert len(active_tiles_upper) == tile_coder_2d.num_tilings
    assert all(0 <= t < tile_coder_2d.total_tiles for t in active_tiles_lower)
    assert all(0 <= t < tile_coder_2d.total_tiles for t in active_tiles_upper)

def test_get_active_tiles_state_out_of_bounds(tile_coder_2d):
    """Prueba que el clipping funciona para estados fuera de los límites."""
    state_below = [-2.0, -10.0]
    state_above = [2.0, 10.0]
    
    # El estado fuera de los límites debe ser "recortado" al límite más cercano,
    # por lo que debería dar el mismo resultado que un estado en el límite.
    active_tiles_clipped_below = tile_coder_2d.get_active_tiles(state_below)
    active_tiles_on_bound_lower = tile_coder_2d.get_active_tiles([-1.0, -5.0])
    
    active_tiles_clipped_above = tile_coder_2d.get_active_tiles(state_above)
    active_tiles_on_bound_upper = tile_coder_2d.get_active_tiles([1.0, 5.0])
    
    # Comparamos los conjuntos para ignorar el orden
    assert set(active_tiles_clipped_below) == set(active_tiles_on_bound_lower)
    assert set(active_tiles_clipped_above) == set(active_tiles_on_bound_upper)
