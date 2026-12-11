import numpy as np
import pytest

from astropy.table import MaskedColumn, Table, QTable
import astropy.units as u
from astropy.tests.helper import assert_quantity_allclose
from glue.core import Data, DataCollection


@pytest.mark.parametrize('table_class', (Table, QTable))
def test_table(table_class):

    data_collection = DataCollection()

    ra = [9.417, 9.422] * u.deg
    dec = [-33.702, -33.714] * u.deg
    flux = [1, 1] * u.Jy
    label = ['test1', 'test2']
    columns = ['label', 'ra', 'dec', 'flux']
    table = table_class(data=[label, ra, dec, flux], names=columns)

    data_collection['test table'] = table
    data = data_collection['test table']
    assert isinstance(data, Data)

    table_from_data = data.get_object(cls=table_class)
    assert isinstance(table_from_data, table_class)

    for column in columns:
        print(table[column])
        print(table_from_data[column])
        if column == 'label':
            assert np.all(table[column] == table[column])
        else:
            assert_quantity_allclose(table[column].value, table_from_data[column].value)


@pytest.mark.parametrize('table_class', (Table, QTable))
def test_table_masked_string(table_class):

    column = MaskedColumn(['star', 'galaxy', 'quasar'], mask=[False, True, False])
    table = table_class({'kind': column})

    data_collection = DataCollection()
    data_collection['test table'] = table
    data = data_collection['test table']

    assert list(data['kind']) == ['star', '', 'quasar']


@pytest.mark.parametrize('table_class', (Table, QTable))
def test_table_masked_boolean(table_class):

    column = MaskedColumn([True, False, False], mask=[False, True, False])
    table = table_class({'flag': column})

    data_collection = DataCollection()
    data_collection['test table'] = table
    data = data_collection['test table']

    np.testing.assert_equal(data['flag'], [1, np.nan, 0])
