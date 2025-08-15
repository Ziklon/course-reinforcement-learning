import numpy as np

class TileCoder:
    """
    Discretiza un espacio de estados continuo usando múltiples tilings desplazados.
    """
    def __init__(self, num_tilings, tiles_per_dim, state_bounds):
        self.num_tilings   = num_tilings
        self.state_bounds  = np.array(state_bounds)

        if isinstance(tiles_per_dim, int):
            num_dims = len(self.state_bounds)
            self.tiles_per_dim = np.array([tiles_per_dim] * num_dims)
        else:
            self.tiles_per_dim = np.array(tiles_per_dim)

        # ancho de cada tesela en cada dimensión
        self.tile_widths   = (self.state_bounds[:,1] - self.state_bounds[:,0]) / (self.tiles_per_dim - 1)
        # offsets para cada tiling (desplazamientos)
        self.offsets       = (np.arange(num_tilings) * -1.0/num_tilings)[...,None] * self.tile_widths
        # total de celdas posibles
        self.total_tiles   = num_tilings * np.prod(self.tiles_per_dim)

    def get_active_tiles(self, state):
        # 1) recortar dentro de bounds
        st = np.clip(state, self.state_bounds[:,0], self.state_bounds[:,1])
        # 2) normalizar y aplicar offsets
        scaled = (st - self.state_bounds[:,0]) / self.tile_widths
        active = []
        for i in range(self.num_tilings):
            base = i * np.prod(self.tiles_per_dim)
            coords = np.floor(scaled + self.offsets[i]).astype(int)
            # índice único
            idx = base + sum(coords[d] * np.prod(self.tiles_per_dim[:d])
                             for d in range(len(coords)))
            active.append(int(idx))
        return active

    def get_tile_bounds(self, tile_index):
        """
        Calcula los límites en el espacio de estados continuo para un índice de tesela dado.
        Devuelve una lista de tuplas [(min_d0, max_d0), (min_d1, max_d1), ...].
        """
        if not (0 <= tile_index < self.total_tiles):
            raise ValueError("Índice de tesela fuera de rango.")

        # 1. Identificar el tiling y el índice local
        tiles_per_tiling = np.prod(self.tiles_per_dim)
        tiling_index = tile_index // tiles_per_tiling
        local_index = tile_index % tiles_per_tiling

        # 2. Convertir el índice local de vuelta a coordenadas
        coords = np.zeros(len(self.tiles_per_dim), dtype=int)
        for d in reversed(range(len(self.tiles_per_dim))):
            radix = np.prod(self.tiles_per_dim[:d])
            coords[d] = local_index // radix
            local_index %= radix

        # 3. Convertir coordenadas a límites continuos
        tiling_offset = self.offsets[tiling_index]
        
        min_vals = self.state_bounds[:, 0] + (coords - tiling_offset) * self.tile_widths
        max_vals = self.state_bounds[:, 0] + (coords + 1 - tiling_offset) * self.tile_widths
        
        return list(zip(min_vals, max_vals))